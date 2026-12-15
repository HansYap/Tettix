package main

import (
	"context"
	"errors"
	"sync"
	"time"
)

// ErrQueueFull is returned immediately when the bounded admission queue is at capacity,
// allowing the HTTP layer to reply with 429 Too Many Requests + Retry-After.
var ErrQueueFull = errors.New("admission queue full")

// SchedulerConfig controls Continuum-style session priority and admission backpressure.
type SchedulerConfig struct {
	MaxInFlight        int           // Max concurrent requests allowed into upstream GPU
	MaxQueue           int           // Max waiting requests before HTTP 429 backpressure
	SessionTTL         time.Duration // Continuum TTL: how long a session's KV cache counts as warm
	AgingPerSec        float64       // Priority points gained per second waited (anti-starvation)
	DisablePriority    bool          // A/B toggle: true = plain FIFO, false = Continuum priority
	MaxTrackedSessions int           // Memory cap on tracked session timestamps
}

// SchedulerStats exposes live telemetry at GET /proxy/stats.
type SchedulerStats struct {
	InFlight       int     `json:"in_flight"`
	Queued         int     `json:"queued"`
	Rejected429    int64   `json:"rejected_429_total"`
	Admitted       int64   `json:"admitted_total"`
	ActiveSessions int     `json:"active_sessions"`
	AvgQueueWaitMs float64 `json:"avg_queue_wait_ms"`
}

type waiter struct {
	sessionID  string
	turnIdx    int
	enqueuedAt time.Time
	ready      chan struct{}
}

// Scheduler enforces a bounded concurrency gate with Continuum-style session priority.
type Scheduler struct {
	cfg             SchedulerConfig
	mu              sync.Mutex
	inFlight        int
	waiters         []*waiter
	sessionLastSeen map[string]time.Time
	admittedTotal   int64
	rejected429     int64
	totalWaitMs     float64
	nowFunc         func() time.Time
}

// NewScheduler initializes a bounded scheduler with safe defaults.
func NewScheduler(cfg SchedulerConfig) *Scheduler {
	if cfg.MaxInFlight <= 0 {
		cfg.MaxInFlight = 16
	}
	if cfg.MaxQueue < 0 {
		cfg.MaxQueue = 0
	}
	if cfg.SessionTTL <= 0 {
		cfg.SessionTTL = 30 * time.Second
	}
	if cfg.AgingPerSec < 0 {
		cfg.AgingPerSec = 0
	}
	if cfg.MaxTrackedSessions <= 0 {
		cfg.MaxTrackedSessions = 1024
	}
	return &Scheduler{
		cfg:             cfg,
		sessionLastSeen: make(map[string]time.Time),
		nowFunc:         time.Now,
	}
}

// --- YOUR 2 INTERVIEW-CRITICAL BLANKS (Level 1) ---

// priorityScore computes a Continuum-style priority score for one waiting request:
//   - Continuing turns get +100.0 per turnIdx (finishes active sessions fast, freeing GPU KV cache).
//   - Sessions seen within SessionTTL get +50.0 (their KV cache is still warm on GPU).
//   - Waiting requests gain agingPerSec points per second waited (prevents Turn-0 starvation).
// If waited < 0 (clock skew), clamp waited to 0 so scores never go negative.
func priorityScore(turnIdx int, isWarm bool, waited time.Duration, agingPerSec float64) float64 {
	
	score := float64(turnIdx) * 100.0

	if isWarm {
		score += 50.0
	}

	if waited > 0 {
		score += waited.Seconds() * agingPerSec
	}
	return score
}

// selectBestWaiterIdx chooses which index in waiters should receive the freed GPU slot.
// Caller holds s.mu and guarantees len(waiters) > 0.
//   - If s.cfg.DisablePriority is true: return 0 (pure FIFO).
//   - Otherwise: pick the waiter with the highest priorityScore at time `now`
//     (using s.isSessionWarmLocked(w.sessionID, now)).
//   - Break ties by keeping the earlier arrival (strictly greater `score > bestScore`).
func (s *Scheduler) selectBestWaiterIdx(waiters []*waiter, now time.Time) int {
	
	if s.cfg.DisablePriority || len(waiters) == 1 {
		return 0
	}

	w0 := waiters[0]
	bestIdx := 0
	bestScore := priorityScore(
		w0.turnIdx,
		s.isSessionWarmLocked(w0.sessionID, now),
		now.Sub(w0.enqueuedAt),
		s.cfg.AgingPerSec,
	)

	for i := 1; i < len(waiters); i++ {
		w := waiters[i]
		
		score := priorityScore(
			w.turnIdx,
			s.isSessionWarmLocked(w.sessionID, now),
			now.Sub(w.enqueuedAt),
			s.cfg.AgingPerSec,
		)

		if score > bestScore {
			bestScore = score
			bestIdx = i
		}
	}

	return bestIdx
}

// --- CONCURRENCY & BACKPRESSURE PLUMBING (Written in Full) ---

// Acquire waits for a GPU concurrency slot (or returns ErrQueueFull / ctx.Err()).
// The caller MUST defer release() once Acquire succeeds.
func (s *Scheduler) Acquire(ctx context.Context, sessionID string, turnIdx int) (func(), float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}

	s.mu.Lock()
	if s.inFlight < s.cfg.MaxInFlight {
		s.inFlight++
		s.admittedTotal++
		s.mu.Unlock()
		return s.makeRelease(sessionID), 0, nil
	}
	if len(s.waiters) >= s.cfg.MaxQueue {
		s.rejected429++
		s.mu.Unlock()
		return nil, 0, ErrQueueFull
	}

	enqueued := s.nowFunc()
	w := &waiter{
		sessionID:  sessionID,
		turnIdx:    turnIdx,
		enqueuedAt: enqueued,
		ready:      make(chan struct{}),
	}
	s.waiters = append(s.waiters, w)
	s.mu.Unlock()

	select {
	case <-w.ready:
		waitMs := float64(s.nowFunc().Sub(enqueued).Microseconds()) / 1000.0
		if waitMs < 0 {
			waitMs = 0
		}
		s.mu.Lock()
		s.admittedTotal++
		s.totalWaitMs += waitMs
		s.mu.Unlock()
		return s.makeRelease(sessionID), waitMs, nil

	case <-ctx.Done():
		s.mu.Lock()
		removed := s.removeWaiterLocked(w)
		s.mu.Unlock()
		if !removed {
			// Race guard: releaseSlot() already handed us a slot just as ctx cancelled.
			// Hand it back immediately (with empty sessionID) so inFlight never leaks.
			s.releaseSlot("")
		}
		waitMs := float64(s.nowFunc().Sub(enqueued).Microseconds()) / 1000.0
		return nil, waitMs, ctx.Err()
	}
}

func (s *Scheduler) makeRelease(sessionID string) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			s.releaseSlot(sessionID)
		})
	}
}

func (s *Scheduler) releaseSlot(sessionID string) {
	s.mu.Lock()
	now := s.nowFunc()
	if sessionID != "" {
		s.recordSessionLocked(sessionID, now)
	}
	if len(s.waiters) > 0 {
		idx := s.selectBestWaiterIdx(s.waiters, now)
		if idx < 0 || idx >= len(s.waiters) {
			idx = 0
		}
		next := s.waiters[idx]
		copy(s.waiters[idx:], s.waiters[idx+1:])
		s.waiters[len(s.waiters)-1] = nil // release pointer for GC
		s.waiters = s.waiters[:len(s.waiters)-1]
		s.mu.Unlock()
		close(next.ready)
		return
	}
	s.inFlight--
	s.mu.Unlock()
}

func (s *Scheduler) removeWaiterLocked(target *waiter) bool {
	for i, w := range s.waiters {
		if w == target {
			copy(s.waiters[i:], s.waiters[i+1:])
			s.waiters[len(s.waiters)-1] = nil
			s.waiters = s.waiters[:len(s.waiters)-1]
			return true
		}
	}
	return false
}

func (s *Scheduler) isSessionWarmLocked(sessionID string, now time.Time) bool {
	if sessionID == "" || sessionID == "sess_unknown" {
		return false
	}
	last, ok := s.sessionLastSeen[sessionID]
	return ok && now.Sub(last) <= s.cfg.SessionTTL
}

// recordSessionLocked updates session TTL state while strictly capping map memory.
func (s *Scheduler) recordSessionLocked(sessionID string, now time.Time) {
	if sessionID == "" || sessionID == "sess_unknown" {
		return
	}
	s.sessionLastSeen[sessionID] = now
	if len(s.sessionLastSeen) <= s.cfg.MaxTrackedSessions {
		return
	}
	// First sweep expired sessions outside SessionTTL.
	for id, ts := range s.sessionLastSeen {
		if now.Sub(ts) > s.cfg.SessionTTL {
			delete(s.sessionLastSeen, id)
		}
	}
	// If still over cap (burst of unique sessions), evict oldest entry.
	for len(s.sessionLastSeen) > s.cfg.MaxTrackedSessions {
		oldestID := ""
		var oldestTS time.Time
		for id, ts := range s.sessionLastSeen {
			if oldestID == "" || ts.Before(oldestTS) {
				oldestID = id
				oldestTS = ts
			}
		}
		delete(s.sessionLastSeen, oldestID)
	}
}

// Stats returns a thread-safe telemetry snapshot for /proxy/stats.
func (s *Scheduler) Stats() SchedulerStats {
	s.mu.Lock()
	defer s.mu.Unlock()

	now := s.nowFunc()
	active := 0
	for _, ts := range s.sessionLastSeen {
		if now.Sub(ts) <= s.cfg.SessionTTL {
			active++
		}
	}
	avgWait := 0.0
	if s.admittedTotal > 0 {
		avgWait = s.totalWaitMs / float64(s.admittedTotal)
	}
	return SchedulerStats{
		InFlight:       s.inFlight,
		Queued:         len(s.waiters),
		Rejected429:    s.rejected429,
		Admitted:       s.admittedTotal,
		ActiveSessions: active,
		AvgQueueWaitMs: avgWait,
	}
}
