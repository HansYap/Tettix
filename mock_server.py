"""Tyranid Module 2: Tiny local mock OpenAI SSE server (0 GPU units, pure Python stdlib).

Imitates how vLLM and SGLang behave over HTTP so we can build, test, and break
our benchmark runner locally before spending Colab Pro GPU credits.

Offline check:  python3 mock_server.py --check
Run server:     python3 mock_server.py --port 8000
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Bounded in-memory prefix cache (holds up to 256 seen prefixes so RAM never grows forever)
PREFIX_CACHE: deque[str] = deque(maxlen=256)
# Lock stops two concurrent threads from mutating PREFIX_CACHE / STATS at the exact same instant
CACHE_LOCK = threading.Lock()
STATS = {"hits": 0, "queries": 0}

# Server timing knobs (seconds)
HIT_TTFT_S = 0.03    # 30 ms when system prompt prefix is already cached
MISS_TTFT_S = 0.25   # 250 ms when server must re-read the whole prompt from scratch
TOKEN_GAP_S = 0.015  # 15 ms between streamed chunks (~66 chunks/sec)
FAIL_RATE = 0.0      # Optional simulated HTTP 500 failure rate for break-it tests

# A valid tool-call JSON reply broken into small chunks to simulate token streaming
_SAMPLE_CHUNKS = [
    '{"tool_name": ',
    '"rollback_deploy", ',
    '"arguments": {"service": ',
    '"checkout-api", ',
    '"region": "ap-southeast-1", ',
    '"window_minutes": 15, ',
    '"threshold": 180.0}, ',
    '"reasoning_steps": ["Latency spiked."], ',
    '"priority": 1, ',
    '"requires_approval": true}',
]


# --- YOUR 2 INTERVIEW-CRITICAL BLANKS (Level 1+) ---

def check_and_update_cache(prefix_key: str) -> bool:
    """Record a prefix lookup and return True on cache HIT, False on cache MISS.

    """
    with CACHE_LOCK:
        STATS["queries"] += 1
        if prefix_key in PREFIX_CACHE:
            STATS["hits"] += 1
            return True
        else:
            PREFIX_CACHE.append(prefix_key)
            return False


def format_sse_chunk(token_text: str) -> str:
    """Format one streamed text piece as an OpenAI Server-Sent Events (SSE) line.
"""
    choice_dict = {"choices": [{"index": 0, "delta": {"content": token_text}}]}
    json_str = json.dumps(choice_dict)
    return f"data: {json_str}\n\n"



# --- HTTP Server Plumbing (Stdlib ThreadingHTTPServer) ---

class MockLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep terminal output quiet under heavy concurrent load
        return

    def _send_json(self, code: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if self.path == "/metrics":
            with CACHE_LOCK:
                hits, queries = STATS["hits"], STATS["queries"]
            text = (
                f"mock_prefix_cache_hits_total {hits}\n"
                f"mock_prefix_cache_queries_total {queries}\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages") or []
            first_msg = str(messages[0].get("content", "")) if messages else ""
        except Exception:
            self._send_json(400, {"error": "invalid json body"})
            return

        if FAIL_RATE > 0 and random.random() < FAIL_RATE:
            self._send_json(500, {"error": "simulated server overload"})
            return

        # Real prefix caches check the opening tokens; here we key on the first 200 chars
        is_hit = check_and_update_cache(first_msg[:200])
        time.sleep(HIT_TTFT_S if is_hit else MISS_TTFT_S)

        if not body.get("stream", False):
            self._send_json(200, {"choices": [{"message": {"role": "assistant", "content": "".join(_SAMPLE_CHUNKS)}}]})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        for idx, chunk in enumerate(_SAMPLE_CHUNKS):
            if idx > 0:
                time.sleep(TOKEN_GAP_S)
            try:
                self.wfile.write(format_sse_chunk(chunk).encode("utf-8"))
                self.wfile.flush()
            except BrokenPipeError:
                return

        # Final usage chunk shaped like vLLM's (--enable-prompt-tokens-details). Token counts are
        # rough chars/4 estimates; real servers count exact tokens with the model's tokenizer.
        usage = {
            "prompt_tokens": sum(len(str(m.get("content", ""))) for m in messages) // 4,
            "completion_tokens": len(_SAMPLE_CHUNKS),
            "prompt_tokens_details": {"cached_tokens": len(first_msg) // 4 if is_hit else 0},
        }
        try:
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
            return


# --- Offline Self-Test ---

def _run_offline_check() -> None:
    PREFIX_CACHE.clear()
    STATS["hits"] = 0
    STATS["queries"] = 0

    assert check_and_update_cache("sys_prompt_A") is False, "First time seeing prefix must be a MISS"
    assert check_and_update_cache("sys_prompt_A") is True, "Second time seeing same prefix must be a HIT"
    assert check_and_update_cache("sabotaged_B") is False, "Different prefix must be a MISS"
    assert STATS == {"hits": 1, "queries": 3}, f"Unexpected stats: {STATS}"

    line = format_sse_chunk("hello")
    assert line.startswith("data: ") and line.endswith("\n\n"), f"Bad SSE framing: {line!r}"
    parsed = json.loads(line[len("data: "):].strip())
    assert parsed["choices"][0]["delta"]["content"] == "hello", f"Bad SSE JSON payload: {parsed}"

    print("ALL MOCK SERVER CHECKS PASSED!")
    print(f"  Sample SSE frame: {line!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tyranid local mock OpenAI SSE server")
    parser.add_argument("--check", action="store_true", help="Run offline unit tests on TODO blanks")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--fail-rate", type=float, default=0.0, help="Fraction of requests returning HTTP 500 (0.0-1.0)")
    args = parser.parse_args()

    if args.check:
        _run_offline_check()
    else:
        FAIL_RATE = max(0.0, min(1.0, args.fail_rate))
        server = ThreadingHTTPServer(("127.0.0.1", args.port), MockLLMHandler)
        print(f"Mock LLM server listening on http://127.0.0.1:{args.port} (fail_rate={FAIL_RATE})")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down mock server.")
            server.server_close()
