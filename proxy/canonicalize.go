package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// volatileLineRe matches a dynamic first line in a system prompt, such as:
//   - "s00_t00@2026-12-06T12:00:00+00:00\n" (from workload.py --sabotage)
//   - "request_id: abc123\n" or "timestamp=2026-12-12T00:00:00Z\n"
var volatileLineRe = regexp.MustCompile(
	`^(?:[A-Za-z0-9_.-]+@\d{4}-\d{2}-\d{2}T[^\n]+|(?:request_id|req_id|timestamp|date)\s*[:=][^\n]+)\r?\n`,
)

// Keeps stdlib helpers imported while TODO blanks are unfilled (Go forbids unused imports).
var (
	_ = sort.SliceStable
	_ = volatileLineRe
)

// CanonicalResult holds the rewritten request body plus routing metadata
// extracted for the Continuum session scheduler.
type CanonicalResult struct {
	Body          []byte // Ready-to-forward OpenAI JSON bytes
	SessionID     string // X-Session-ID header if set, else sha256[:12] of first user message
	TurnIdx       int    // Count of prior "assistant" messages (0 = Turn 0, 1 = Turn 1, ...)
	HoistedPrefix string // Stripped leading line ("" if request was already clean)
	ToolsSorted   bool   // True if tools[] order actually changed
	Rewritten     bool   // True if Body changed
}

// --- YOUR 2 INTERVIEW-CRITICAL BLANKS (Level 1) ---

// hoistVolatilePrefix checks whether messages[0] is a "system" message starting
// with a volatile metadata line matching volatileLineRe. If so—and if at least
// one "user" message exists—it strips that leading line from messages[0] and
// appends "\n[hoisted: <trimmed-line>]" to the LAST "user" message's content.
// Returns the trimmed hoisted line, or "" if nothing was changed.
func hoistVolatilePrefix(messages []map[string]any) string {

	if len(messages) == 0 || messages[0]["role"] != "system" {
		return ""
	}

	sysContent, ok := messages[0]["content"].(string)
	if !ok {
		return ""
	}

	match := volatileLineRe.FindString(sysContent)
	if match == "" {
		return ""
	}

	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i]["role"] != "user" {
			continue
		}

		userContent, ok := messages[i]["content"].(string)
		if !ok {
			continue
		}

		hoisted := strings.TrimSpace(match)
		messages[0]["content"] = sysContent[len(match):]
		messages[i]["content"] = userContent + "\n[hoisted: " + hoisted + "]"
		return hoisted

	}
		
	return ""
}

// sortTools sorts an OpenAI tools slice alphabetically by tool name in-place
// using sort.SliceStable, and returns true ONLY if the slice order actually changed.
func sortTools(tools []map[string]any) bool {
	
	if len(tools) <= 1 {
		return false
	}

	needsSort := false
	for i := 1; i < len(tools); i++ {
		if extractToolName(tools[i-1]) > extractToolName(tools[i]) {
			needsSort = true
			break
		}
	}

	if !needsSort {
		return false
	}

	sort.SliceStable(tools, func(i, j int) bool {
		return extractToolName(tools[i]) < extractToolName(tools[j])
	}) 

	return true
}

// --- CANONICALIZER PLUMBING (Written in Full) ---

// extractToolName safely pulls the tool's name from either OpenAI format
// ({"type":"function","function":{"name":"..."}}) or flat format ({"name":"..."}).
func extractToolName(tool map[string]any) string {
	if fn, ok := tool["function"].(map[string]any); ok {
		if name, ok := fn["name"].(string); ok {
			return name
		}
	}
	if name, ok := tool["name"].(string); ok {
		return name
	}
	return ""
}

// extractSessionAndTurn identifies the conversation thread and turn depth
// without requiring custom client headers (works with stock bench.py & OpenAI SDKs).
func extractSessionAndTurn(messages []map[string]any, sessionHeader string) (string, int) {
	turnIdx := 0
	firstUser := ""
	for _, msg := range messages {
		role, _ := msg["role"].(string)
		if role == "assistant" {
			turnIdx++
		}
		if firstUser == "" && role == "user" {
			if text, ok := msg["content"].(string); ok {
				firstUser = text
			}
		}
	}

	if id := strings.TrimSpace(sessionHeader); id != "" {
		return id, turnIdx
	}
	if firstUser == "" {
		return "sess_unknown", turnIdx
	}
	sum := sha256.Sum256([]byte(firstUser))
	return "sess_" + hex.EncodeToString(sum[:6]), turnIdx
}

// CanonicalizeRequest normalizes an OpenAI /v1/chat/completions JSON body so
// shared prefixes remain byte-identical for vLLM/SGLang KV-cache reuse.
func CanonicalizeRequest(rawBody []byte, sessionHeader string) (CanonicalResult, error) {
	// json.RawMessage preserves untouched fields (response_format, stream_options, etc.) verbatim.
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(rawBody, &payload); err != nil {
		return CanonicalResult{}, fmt.Errorf("invalid json body: %w", err)
	}

	res := CanonicalResult{Body: rawBody, SessionID: "sess_unknown"}

	if rawMsgs, ok := payload["messages"]; ok {
		var messages []map[string]any
		if err := json.Unmarshal(rawMsgs, &messages); err != nil {
			return CanonicalResult{}, fmt.Errorf("invalid messages field: %w", err)
		}

		// Extract session ID BEFORE hoisting so Turn 0's first user message matches Turn 1's history.
		res.SessionID, res.TurnIdx = extractSessionAndTurn(messages, sessionHeader)

		if hoisted := hoistVolatilePrefix(messages); hoisted != "" {
			encoded, err := json.Marshal(messages)
			if err != nil {
				return CanonicalResult{}, fmt.Errorf("encode messages: %w", err)
			}
			payload["messages"] = encoded
			res.HoistedPrefix = hoisted
			res.Rewritten = true
		}
	}

	if rawTools, ok := payload["tools"]; ok {
		var tools []map[string]any
		if err := json.Unmarshal(rawTools, &tools); err == nil {
			if sortTools(tools) {
				encoded, err := json.Marshal(tools)
				if err != nil {
					return CanonicalResult{}, fmt.Errorf("encode tools: %w", err)
				}
				payload["tools"] = encoded
				res.ToolsSorted = true
				res.Rewritten = true
			}
		}
	}

	if res.Rewritten {
		out, err := json.Marshal(payload)
		if err != nil {
			return CanonicalResult{}, fmt.Errorf("encode canonical body: %w", err)
		}
		res.Body = out
	}

	return res, nil
}
