package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"strconv"
	"sync/atomic"
	"syscall"
	"time"
)

const maxRequestBodyBytes = 4 << 20 // 4 MiB hard cap on incoming JSON bodies (bounded RAM)

// ProxyServer wraps the Prompt Canonicalizer, Continuum Scheduler, and streaming ReverseProxy.
type ProxyServer struct {
	upstream            *url.URL
	reverseProxy        *httputil.ReverseProxy
	sched               *Scheduler
	disableCanonicalize bool
	disablePriority     bool

	requestsTotal    atomic.Int64
	rewrittenTotal   atomic.Int64
	toolsSortedTotal atomic.Int64
}

func NewProxyServer(upstream *url.URL, schedCfg SchedulerConfig, disableCanonicalize bool) *ProxyServer {
	transport := &http.Transport{
		MaxIdleConns:          schedCfg.MaxInFlight + 16,
		MaxIdleConnsPerHost:   schedCfg.MaxInFlight + 16,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 120 * time.Second,
	}

	rp := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(upstream)
		},
		Transport:     transport,
		FlushInterval: -1, // Flush every SSE chunk immediately so TTFT is never buffered
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			if errors.Is(err, context.Canceled) {
				return
			}
			log.Printf("upstream error on %s %s: %v", r.Method, r.URL.Path, err)
			writeJSONError(w, http.StatusBadGateway, "upstream engine unavailable")
		},
	}

	return &ProxyServer{
		upstream:            upstream,
		reverseProxy:        rp,
		sched:               NewScheduler(schedCfg),
		disableCanonicalize: disableCanonicalize,
		disablePriority:     schedCfg.DisablePriority,
	}
}

func (p *ProxyServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet && r.URL.Path == "/proxy/stats" {
		p.handleStats(w)
		return
	}
	if r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions" {
		p.handleChatCompletions(w, r)
		return
	}
	// Transparent pass-through for /health, /metrics, /v1/models, etc.
	p.reverseProxy.ServeHTTP(w, r)
}

func (p *ProxyServer) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	p.requestsTotal.Add(1)

	// 1. Read body with a strict size cap so huge payloads can never OOM the proxy.
	rawBody, err := io.ReadAll(io.LimitReader(r.Body, maxRequestBodyBytes+1))
	_ = r.Body.Close()
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "failed to read request body")
		return
	}
	if len(rawBody) > maxRequestBodyBytes {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds 4 MiB limit")
		return
	}

	// 2. Canonicalize prompt & extract (SessionID, TurnIdx) for Continuum scheduling.
	outBody := rawBody
	sessionID := "sess_unknown"
	turnIdx := 0

	if !p.disableCanonicalize || !p.disablePriority {
		canon, err := CanonicalizeRequest(rawBody, r.Header.Get("X-Session-ID"))
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error())
			return
		}
		sessionID = canon.SessionID
		turnIdx = canon.TurnIdx

		if !p.disableCanonicalize {
			outBody = canon.Body
			if canon.Rewritten {
				p.rewrittenTotal.Add(1)
			}
			if canon.ToolsSorted {
				p.toolsSortedTotal.Add(1)
			}
		}
	}

	// 3. Continuum admission gate & session-priority queue.
	release, _, err := p.sched.Acquire(r.Context(), sessionID, turnIdx)
	if err != nil {
		if errors.Is(err, ErrQueueFull) {
			w.Header().Set("Retry-After", "1")
			writeJSONError(w, http.StatusTooManyRequests, "proxy admission queue full")
			return
		}
		// Client cancelled while waiting in queue.
		return
	}
	defer release()

	// 4. Replace request body and sync Content-Length (required by mock_server.py & strict HTTP servers).
	r.Body = io.NopCloser(bytes.NewReader(outBody))
	r.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(outBody)), nil
	}
	r.ContentLength = int64(len(outBody))
	r.Header.Set("Content-Length", strconv.Itoa(len(outBody)))
	r.Header.Del("Transfer-Encoding")

	p.reverseProxy.ServeHTTP(w, r)
}

func (p *ProxyServer) handleStats(w http.ResponseWriter) {
	st := p.sched.Stats()
	resp := struct {
		RequestsTotal       int64 `json:"requests_total"`
		RewrittenTotal      int64 `json:"rewritten_total"`
		ToolsSortedTotal    int64 `json:"tools_sorted_total"`
		CanonicalizeEnabled bool  `json:"canonicalize_enabled"`
		PriorityEnabled     bool  `json:"priority_enabled"`
		SchedulerStats
	}{
		RequestsTotal:       p.requestsTotal.Load(),
		RewrittenTotal:      p.rewrittenTotal.Load(),
		ToolsSortedTotal:    p.toolsSortedTotal.Load(),
		CanonicalizeEnabled: !p.disableCanonicalize,
		PriorityEnabled:     !p.disablePriority,
		SchedulerStats:      st,
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

func main() {
	listenAddr := flag.String("listen", ":8080", "Address for proxy to listen on")
	upstreamRaw := flag.String("upstream", "http://127.0.0.1:8000", "Upstream LLM engine URL")
	maxInFlight := flag.Int("max-inflight", 16, "Max concurrent requests forwarded to upstream GPU (Stage 1b/2 tuned value)")
	maxQueue := flag.Int("max-queue", 64, "Max waiting requests before HTTP 429 backpressure")
	sessionTTL := flag.Duration("session-ttl", 30*time.Second, "Continuum TTL for warm session KV cache")
	agingPerSec := flag.Float64("aging-per-sec", 3.0, "Priority points gained per second waited (3.0 keeps a warm Turn-1 ahead of a new Turn-0 for 50s)")
	disableCanon := flag.Bool("disable-canonicalize", false, "Disable prompt canonicalization (A/B toggle)")
	disablePrio := flag.Bool("disable-priority", false, "Disable Continuum priority and use FIFO (A/B toggle)")
	flag.Parse()

	upstreamURL, err := url.Parse(*upstreamRaw)
	if err != nil || upstreamURL.Scheme == "" || upstreamURL.Host == "" {
		log.Fatalf("invalid --upstream URL %q", *upstreamRaw)
	}

	proxy := NewProxyServer(upstreamURL, SchedulerConfig{
		MaxInFlight:     *maxInFlight,
		MaxQueue:        *maxQueue,
		SessionTTL:      *sessionTTL,
		AgingPerSec:     *agingPerSec,
		DisablePriority: *disablePrio,
	}, *disableCanon)

	srv := &http.Server{
		Addr:              *listenAddr,
		Handler:           proxy,
		ReadHeaderTimeout: 10 * time.Second,
	}

	// Graceful shutdown on Ctrl+C / SIGTERM so in-flight streams finish cleanly.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	go func() {
		<-ctx.Done()
		log.Println("shutting down proxy...")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()

	log.Printf(
		"Tettix Layer-1 Proxy listening on %s -> %s (max_inflight=%d, max_queue=%d, ttl=%s, canonicalize=%v, priority=%v)",
		*listenAddr, upstreamURL.String(), *maxInFlight, *maxQueue, *sessionTTL, !*disableCanon, !*disablePrio,
	)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("proxy listen failed: %v", err)
	}
}
