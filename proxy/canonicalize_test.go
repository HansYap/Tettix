package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestHoistVolatilePrefix_SabotagedPair(t *testing.T) {
	baseSys := "You are Tyranid-SRE, an autonomous AI platform incident-response agent."
	user0 := "Alert fired: llm-gateway in ap-southeast-1 hit p99=500ms (SLO 250ms)."

	turn0 := map[string]any{
		"model":          "Qwen/Qwen2.5-3B-Instruct",
		"temperature":    0.0,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
		"response_format": map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "agent_action",
				"strict": true,
			},
		},
		"messages": []map[string]any{
			{"role": "system", "content": "s00_t00@2026-12-06T12:00:00+00:00\n" + baseSys},
			{"role": "user", "content": user0},
		},
	}

	turn1 := map[string]any{
		"model": "Qwen/Qwen2.5-3B-Instruct",
		"messages": []map[string]any{
			{"role": "system", "content": "s00_t01@2026-12-06T12:00:01+00:00\n" + baseSys},
			{"role": "user", "content": user0},
			{"role": "assistant", "content": `{"tool_name":"query_metrics"}`},
			{"role": "user", "content": "Tool result: p99=500ms confirmed. Pull error logs."},
		},
	}

	raw0, _ := json.Marshal(turn0)
	raw1, _ := json.Marshal(turn1)

	res0, err := CanonicalizeRequest(raw0, "")
	if err != nil {
		t.Fatalf("turn0 unexpected error: %v", err)
	}
	res1, err := CanonicalizeRequest(raw1, "")
	if err != nil {
		t.Fatalf("turn1 unexpected error: %v", err)
	}

	if !res0.Rewritten || res0.HoistedPrefix != "s00_t00@2026-12-06T12:00:00+00:00" {
		t.Fatalf("turn0 expected hoisted prefix, got rewritten=%v hoisted=%q", res0.Rewritten, res0.HoistedPrefix)
	}
	if !res1.Rewritten || res1.HoistedPrefix != "s00_t01@2026-12-06T12:00:01+00:00" {
		t.Fatalf("turn1 expected hoisted prefix, got rewritten=%v hoisted=%q", res1.Rewritten, res1.HoistedPrefix)
	}

	// Both turns must share the exact same SessionID and have TurnIdx 0 vs 1.
	if res0.SessionID != res1.SessionID {
		t.Fatalf("session IDs drifted across turns: %q vs %q", res0.SessionID, res1.SessionID)
	}
	if res0.TurnIdx != 0 || res1.TurnIdx != 1 {
		t.Fatalf("expected turns 0 and 1, got %d and %d", res0.TurnIdx, res1.TurnIdx)
	}

	// Decode rewritten payloads and verify system prompts are now byte-identical.
	var out0, out1 struct {
		Messages       []map[string]any `json:"messages"`
		ResponseFormat map[string]any   `json:"response_format"`
		StreamOptions  map[string]any   `json:"stream_options"`
	}
	_ = json.Unmarshal(res0.Body, &out0)
	_ = json.Unmarshal(res1.Body, &out1)

	sys0, _ := out0.Messages[0]["content"].(string)
	sys1, _ := out1.Messages[0]["content"].(string)
	if sys0 != baseSys || sys1 != baseSys {
		t.Fatalf("system prompts did not match base:\n  sys0=%q\n  sys1=%q", sys0, sys1)
	}

	lastUser1, _ := out1.Messages[len(out1.Messages)-1]["content"].(string)
	if !strings.HasSuffix(lastUser1, "\n[hoisted: s00_t01@2026-12-06T12:00:01+00:00]") {
		t.Fatalf("hoisted tag missing from last user message: %q", lastUser1)
	}

	// Unknown OpenAI fields must pass through untouched.
	if out0.ResponseFormat == nil || out0.StreamOptions == nil {
		t.Fatalf("dropped OpenAI passthrough fields: response_format=%v stream_options=%v", out0.ResponseFormat, out0.StreamOptions)
	}

	// Idempotency: running canonicalization twice must be a no-op.
	again, err := CanonicalizeRequest(res0.Body, "")
	if err != nil {
		t.Fatalf("second pass error: %v", err)
	}
	if again.Rewritten || !bytes.Equal(again.Body, res0.Body) {
		t.Fatalf("expected idempotent second pass, got rewritten=%v", again.Rewritten)
	}
}

func TestHoistVolatilePrefix_EdgeCases(t *testing.T) {
	// 1. Clean prompt should not be rewritten.
	cleanRaw := []byte(`{"messages":[{"role":"system","content":"You are Tyranid-SRE."},{"role":"user","content":"hi"}]}`)
	res, err := CanonicalizeRequest(cleanRaw, "custom-sess")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Rewritten || res.SessionID != "custom-sess" {
		t.Fatalf("expected clean no-op with header session, got rewritten=%v sess=%q", res.Rewritten, res.SessionID)
	}

	// 2. System-only prompt (no user message): must NOT silently drop the volatile line.
	sysOnly := []byte(`{"messages":[{"role":"system","content":"s00_t00@2026-12-06T12:00:00+00:00\nYou are Tyranid-SRE."}]}`)
	res2, err := CanonicalizeRequest(sysOnly, "")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res2.Rewritten {
		t.Fatalf("should not rewrite when no user message exists to receive hoisted metadata")
	}

	// 3. Empty messages must not panic.
	empty := []byte(`{"messages":[]}`)
	if _, err := CanonicalizeRequest(empty, ""); err != nil {
		t.Fatalf("empty messages error: %v", err)
	}
}

func TestSortTools_Deterministic(t *testing.T) {
	raw := []byte(`{
		"messages": [{"role":"user","content":"check metrics"}],
		"tools": [
			{"type":"function","function":{"name":"scale_replicas"}},
			{"type":"function","function":{"name":"fetch_logs"}},
			{"type":"function","function":{"name":"query_metrics"}}
		]
	}`)

	res, err := CanonicalizeRequest(raw, "")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !res.ToolsSorted || !res.Rewritten {
		t.Fatalf("expected tools to be sorted, got ToolsSorted=%v Rewritten=%v", res.ToolsSorted, res.Rewritten)
	}

	var decoded struct {
		Tools []map[string]any `json:"tools"`
	}
	_ = json.Unmarshal(res.Body, &decoded)
	got := []string{
		extractToolName(decoded.Tools[0]),
		extractToolName(decoded.Tools[1]),
		extractToolName(decoded.Tools[2]),
	}
	want := []string{"fetch_logs", "query_metrics", "scale_replicas"}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("tools out of order: got %v, want %v", got, want)
		}
	}

	// Already sorted second pass must return ToolsSorted=false.
	again, err := CanonicalizeRequest(res.Body, "")
	if err != nil {
		t.Fatalf("second pass error: %v", err)
	}
	if again.ToolsSorted || again.Rewritten {
		t.Fatalf("expected already-sorted second pass to be no-op, got ToolsSorted=%v", again.ToolsSorted)
	}

	// Regression test: 2 unsorted tools (catches i < len(tools)-1 off-by-one bugs).
	twoTools := []byte(`{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"zebra"},{"name":"alpha"}]}`)
	resTwo, err := CanonicalizeRequest(twoTools, "")
	if err != nil {
		t.Fatalf("two tools error: %v", err)
	}
	if !resTwo.ToolsSorted {
		t.Fatalf("expected 2 unsorted tools to be sorted, got ToolsSorted=false")
	}

	// Malformed tool entry must not panic.
	malformed := []byte(`{"messages":[{"role":"user","content":"hi"}],"tools":[{},{"name":"alpha"}]}`)
	if _, err := CanonicalizeRequest(malformed, ""); err != nil {
		t.Fatalf("malformed tools should not error: %v", err)
	}
}

func TestInvalidJSON(t *testing.T) {
	if _, err := CanonicalizeRequest([]byte(`{broken`), ""); err == nil {
		t.Fatalf("expected error on malformed JSON")
	}
}
