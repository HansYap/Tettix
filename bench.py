"""Tyranid Module 3: Async streaming benchmark runner (vLLM, SGLang, and local mock_server).

Offline check (no installs):  python3 bench.py --check
Live run against mock:        python3 bench.py --url http://127.0.0.1:8000 --run-id mock_clean
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from workload import AgentRequest, build_eval_suite, build_sessions, check_schema_validity, grade_response


@dataclass
class RequestResult:
    request_id: str
    session_id: int
    turn_idx: int
    ok: bool
    status_code: int | None
    error: str | None
    ttft_ms: float | None
    tpot_ms: float | None
    total_ms: float
    output_chunks: int
    prompt_tokens: int | None
    completion_tokens: int | None
    raw_text: str
    eval_pass: bool | None
    eval_reason: str | None
    # Replay fields: per-request cache report + timeline in seconds since the run started
    cached_tokens: int | None     # prompt tokens served from prefix cache (needs server flag, see _extract_usage)
    submit_s: float | None        # session was ready to send (before waiting for a concurrency slot)
    start_s: float | None         # request actually went out (slot acquired, TTFT clock starts)
    first_token_s: float | None   # first streamed text arrived
    end_s: float | None           # stream finished (or request failed)
    # Two-Axis "Hollow Rescue" gate (Axis 1 = structural_valid, Axis 2 = eval_pass)
    structural_valid: bool | None = None
    structural_reason: str | None = None


# --- YOUR 3 INTERVIEW-CRITICAL BLANKS (Own Line-by-Line) ---

def parse_sse_delta(line: str) -> str | None:
    """Extract the streamed text piece from one OpenAI SSE line, or return None.

    
    """
    line_strip = line.strip() 
    if not line_strip.startswith("data:"):
        return None
    
    suffix = line_strip.removeprefix("data:").strip()
    if suffix == "" or suffix == "[DONE]":
        return None
    
    try:
        data = json.loads(suffix)
        choices = data.get("choices")
        if not choices:
            return None

        content = choices[0].get("delta", {}).get("content")

        if isinstance(content, str) and content != "":
            return content
        else:
            return None

    except json.JSONDecodeError:
        return None


def compute_timings(
    t_start: float,
    t_first: float | None,
    t_end: float,
    chunk_count: int,
) -> tuple[float | None, float | None, float]:
    """Convert perf_counter timestamps (seconds) into (ttft_ms, tpot_ms, total_ms).

    """
    total_ms = (t_end - t_start) * 1000.0
    if t_first is None or chunk_count <= 0:
        return (None, None, total_ms)
    ttft_ms = (t_first - t_start) * 1000.0
    if chunk_count <= 1:
        tpot_ms = None
    else:
        tpot_ms = ((t_end - t_first) / (chunk_count - 1)) * 1000.0
    return (ttft_ms, tpot_ms, total_ms)


def parse_prometheus_metric(metrics_text: str, metric_name: str) -> float | None:
    """Find `metric_name` in raw Prometheus `/metrics` text and return its float value.

    
    """
    for metrics in metrics_text.splitlines():
        line = metrics.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split()
        if len(parts) < 2:
            continue

        name = parts[0].split("{")[0]
        if name == metric_name:
            try:
                return float(parts[-1])
            except ValueError:
                return None
        
    return None




# --- ASYNC BENCHMARK ENGINE (Trace High-Level Flow) ---

def _first_metric(metrics_text: str, names: list[str]) -> float | None:
    for name in names:
        val = parse_prometheus_metric(metrics_text, name)
        if val is not None:
            return val
    return None


def _extract_usage(line: str) -> tuple[int | None, int | None, int | None]:
    """Return (prompt_tokens, completion_tokens, cached_tokens) from the final usage chunk.

    cached_tokens only appears if the server is started with
    vLLM: --enable-prompt-tokens-details   |   SGLang: --enable-cache-report
    """
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return (None, None, None)
    payload = stripped[5:].strip()
    if not payload or payload == "[DONE]":
        return (None, None, None)
    try:
        usage = json.loads(payload).get("usage")
    except json.JSONDecodeError:
        return (None, None, None)
    if not isinstance(usage, dict):
        return (None, None, None)
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return (usage.get("prompt_tokens"), usage.get("completion_tokens"), cached)


def _offsets(run_t0: float, **stamps: float | None) -> dict[str, float | None]:
    """Turn perf_counter stamps into seconds since the run started, so a replay can place each request in time."""
    return {k: (round(v - run_t0, 6) if v is not None else None) for k, v in stamps.items()}


def _percentiles(values: list[float], ps: tuple[int, ...]) -> list[float | None]:
    """Percentiles via numpy's default linear interpolation (same method as vLLM's own benchmark script)."""
    if not values:
        return [None] * len(ps)
    import numpy as np  # lazy import keeps `--check` dependency-free
    return [round(float(v), 2) for v in np.percentile(values, ps)]


def compute_session_jct_stats(
    results: list[RequestResult],
) -> tuple[float | None, float | None, float | None]:
    """Return (mean_s, p50_s, p95_s) end-to-end session Job Completion Time across complete sessions.

    JCT for one session = max(end_s) - min(submit_s) across all its turns.
    Sessions with any failed turn or missing timestamps are excluded so early errors don't look fast.
    """
    by_sess: dict[int, list[RequestResult]] = defaultdict(list)
    for r in results:
        by_sess[r.session_id].append(r)

    jcts: list[float] = []
    for group in by_sess.values():
        if not group or not all(r.ok and r.submit_s is not None and r.end_s is not None for r in group):
            continue
        start = min(r.submit_s for r in group if r.submit_s is not None)
        end = max(r.end_s for r in group if r.end_s is not None)
        jcts.append(max(0.0, end - start))

    if not jcts:
        return (None, None, None)

    jcts.sort()
    n = len(jcts)

    def _lin_pct(p: float) -> float:
        idx = (p / 100.0) * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        return jcts[lo] + (idx - lo) * (jcts[hi] - jcts[lo])

    return (
        round(sum(jcts) / n, 3),
        round(_lin_pct(50.0), 3),
        round(_lin_pct(95.0), 3),
    )


async def _fetch_metrics(client: Any, base_url: str) -> str:
    try:
        resp = await client.get(f"{base_url}/metrics", timeout=5.0)
        return resp.text if resp.status_code == 200 else ""
    except Exception:
        return ""


async def send_one(
    client: Any,
    base_url: str,
    model: str,
    req: AgentRequest,
    sem: asyncio.Semaphore,
    run_t0: float,
) -> RequestResult:
    """Send one streaming chat request, time TTFT/TPOT, and isolate failures."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": req.messages,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if req.response_format is not None:
        payload["response_format"] = req.response_format

    t_submit = time.perf_counter()  # ready to send; may still wait below if all concurrency slots are busy
    async with sem:
        t_start = time.perf_counter()
        t_first: float | None = None
        parts: list[str] = []
        prompt_toks: int | None = None
        comp_toks: int | None = None
        cached_toks: int | None = None

        try:
            async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=180.0) as resp:
                if resp.status_code != 200:
                    t_end = time.perf_counter()
                    return RequestResult(
                        req.request_id, req.session_id, req.turn_idx, False,
                        resp.status_code, f"HTTP {resp.status_code}",
                        None, None, (t_end - t_start) * 1000.0, 0, None, None, "", None, None,
                        cached_tokens=None,
                        **_offsets(run_t0, submit_s=t_submit, start_s=t_start, first_token_s=None, end_s=t_end),
                    )

                async for line in resp.aiter_lines():
                    delta = parse_sse_delta(line)
                    if delta is not None:
                        if t_first is None:
                            t_first = time.perf_counter()
                        parts.append(delta)
                    p_tok, c_tok, cached = _extract_usage(line)
                    if p_tok is not None:
                        prompt_toks, comp_toks, cached_toks = p_tok, c_tok, cached

            t_end = time.perf_counter()
            raw_text = "".join(parts)
            # TPOT divides by the server's exact token count when reported (chunks can carry >1 token)
            ttft_ms, tpot_ms, total_ms = compute_timings(t_start, t_first, t_end, comp_toks or len(parts))
            struct_ok, struct_reason = check_schema_validity(raw_text)
            eval_pass, eval_reason = (grade_response(raw_text, req.expected) if req.expected else (None, None))
            return RequestResult(
                req.request_id, req.session_id, req.turn_idx, True, 200, None,
                ttft_ms, tpot_ms, total_ms, len(parts), prompt_toks, comp_toks,
                raw_text, eval_pass, eval_reason,
                cached_tokens=cached_toks,
                **_offsets(run_t0, submit_s=t_submit, start_s=t_start, first_token_s=t_first, end_s=t_end),
                structural_valid=struct_ok,
                structural_reason=struct_reason,
            )
        except Exception as exc:
            t_end = time.perf_counter()
            return RequestResult(
                req.request_id, req.session_id, req.turn_idx, False, None,
                f"{type(exc).__name__}: {exc}", None, None, (t_end - t_start) * 1000.0,
                len(parts), prompt_toks, comp_toks, "".join(parts), None, None,
                cached_tokens=cached_toks,
                **_offsets(run_t0, submit_s=t_submit, start_s=t_start, first_token_s=t_first, end_s=t_end),
            )


async def run_benchmark(args: argparse.Namespace) -> None:
    import httpx  # Lazy import so `--check` works without installing anything

    base_url = args.url.rstrip("/")
    reqs = (
        build_eval_suite(max_tokens=args.max_tokens, strict_json=args.strict_json, sabotage_prefix=args.sabotage)
        if args.mode == "eval"
        else build_sessions(
            num_sessions=args.sessions,
            turns_per_session=args.turns,
            sabotage_prefix=args.sabotage,
            strict_json=args.strict_json,
            max_tokens=args.max_tokens,
        )
    )

    by_session: dict[int, list[AgentRequest]] = defaultdict(list)
    for r in reqs:
        by_session[r.session_id].append(r)

    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency)
    peak_kv_pct: float | None = None
    sglang_hit_rate: float | None = None
    timeline: list[dict[str, Any]] = []  # every poll sample, not just the peak (replay needs the whole curve)
    stop_poll = asyncio.Event()

    async with httpx.AsyncClient(limits=limits) as client:
        before_metrics = await _fetch_metrics(client, base_url)

        async def _poll_gauges() -> None:
            nonlocal peak_kv_pct, sglang_hit_rate
            while not stop_poll.is_set():
                txt = await _fetch_metrics(client, base_url)
                kv = _first_metric(txt, ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage", "sglang_token_usage"])
                if kv is not None:
                    peak_kv_pct = kv if peak_kv_pct is None else max(peak_kv_pct, kv)
                sg_hit = _first_metric(txt, ["sglang:cache_hit_rate", "sglang_cache_hit_rate"])
                if sg_hit is not None:
                    sglang_hit_rate = sg_hit
                timeline.append({
                    "t_s": round(time.perf_counter() - t0, 3),
                    "kv_cache_pct": kv,
                    # Server-side queue gauges (names to verify on first real vLLM/SGLang run)
                    "running": _first_metric(txt, ["vllm:num_requests_running", "sglang:num_running_reqs"]),
                    "waiting": _first_metric(txt, ["vllm:num_requests_waiting", "sglang:num_queue_reqs"]),
                })
                await asyncio.sleep(0.5)

        async def _run_session(session_reqs: list[AgentRequest]) -> list[RequestResult]:
            out: list[RequestResult] = []
            for r in sorted(session_reqs, key=lambda x: x.turn_idx):
                out.append(await send_one(client, base_url, args.model, r, sem, t0))
            return out

        t0 = time.perf_counter()  # run clock starts BEFORE the poller so timeline and requests share one t=0
        poller = asyncio.create_task(_poll_gauges())
        nested = await asyncio.gather(*[_run_session(s) for s in by_session.values()])
        wall_s = time.perf_counter() - t0
        stop_poll.set()
        await poller
        after_metrics = await _fetch_metrics(client, base_url)

    results = [item for group in nested for item in group]
    hit_names = ["mock_prefix_cache_hits_total", "vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"]
    qry_names = ["mock_prefix_cache_queries_total", "vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"]
    h0, h1 = _first_metric(before_metrics, hit_names), _first_metric(after_metrics, hit_names)
    q0, q1 = _first_metric(before_metrics, qry_names), _first_metric(after_metrics, qry_names)
    hits_delta = (h1 - h0) if (h0 is not None and h1 is not None) else None
    queries_delta = (q1 - q0) if (q0 is not None and q1 is not None) else None
    cache_hit_rate = (
        (hits_delta / queries_delta) if (hits_delta is not None and queries_delta and queries_delta > 0) else sglang_hit_rate
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{args.run_id}.jsonl"
    meta_path = out_dir / f"{args.run_id}_meta.json"
    timeline_path = out_dir / f"{args.run_id}_timeline.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(asdict(row)) + "\n")
    with timeline_path.open("w", encoding="utf-8") as f:
        for sample in timeline:
            f.write(json.dumps(sample) + "\n")

    ok_rows = [r for r in results if r.ok]
    ttfts = [r.ttft_ms for r in ok_rows if r.ttft_ms is not None]
    tpots = [r.tpot_ms for r in ok_rows if r.tpot_ms is not None]
    ttft_p50, ttft_p95, ttft_p99 = _percentiles(ttfts, (50, 95, 99))
    tpot_p50, tpot_p95 = _percentiles(tpots, (50, 95))
    jct_mean_s, jct_p50_s, jct_p95_s = compute_session_jct_stats(results)
    struct_rows = [r for r in ok_rows if r.structural_valid is not None]
    graded_rows = [r for r in ok_rows if r.eval_pass is not None]
    struct_rate = round(sum(1 for r in struct_rows if r.structural_valid) / len(struct_rows), 4) if struct_rows else None
    sem_rate = round(sum(1 for r in graded_rows if r.eval_pass) / len(graded_rows), 4) if graded_rows else None
    hollow_rate = (
        round(sum(1 for r in graded_rows if r.structural_valid and not r.eval_pass) / len(graded_rows), 4)
        if graded_rows else None
    )
    meta = {
        "run_id": args.run_id,
        "engine": args.engine,
        "model": args.model,
        "precision": args.precision,
        "mode": args.mode,
        "sessions": args.sessions,
        "turns": args.turns,
        "concurrency": args.concurrency,
        "sabotage": args.sabotage,
        "strict_json": args.strict_json,
        "grammar_backend": args.grammar_backend,
        "wall_time_s": round(wall_s, 3),
        "total_requests": len(results),
        "ok_requests": len(ok_rows),
        "error_requests": len(results) - len(ok_rows),
        "ttft_p50_ms": ttft_p50,
        "ttft_p95_ms": ttft_p95,
        "ttft_p99_ms": ttft_p99,
        "tpot_p50_ms": tpot_p50,
        "tpot_p95_ms": tpot_p95,
        "session_jct_mean_s": jct_mean_s,
        "session_jct_p50_s": jct_p50_s,
        "session_jct_p95_s": jct_p95_s,
        "timeline_samples": len(timeline),
        "prefix_hits_delta": hits_delta,
        "prefix_queries_delta": queries_delta,
        "prefix_cache_hit_rate": round(cache_hit_rate, 4) if cache_hit_rate is not None else None,
        "peak_kv_cache_pct": round(peak_kv_pct, 4) if peak_kv_pct is not None else None,
        "structural_valid_rate": struct_rate,
        "semantic_pass_rate": sem_rate,
        "hollow_rescue_rate": hollow_rate,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    ttft_str = " / ".join("N/A" if v is None else f"{v:.1f}" for v in (ttft_p50, ttft_p95, ttft_p99))
    jct_str = " / ".join("N/A" if v is None else f"{v:.2f}s" for v in (jct_mean_s, jct_p50_s, jct_p95_s))
    print(f"Saved {len(results)} results -> {jsonl_path} (+ _meta.json, _timeline.jsonl)")
    print(f"  OK: {len(ok_rows)}/{len(results)} | Wall: {wall_s:.2f}s | TTFT p50/p95/p99: {ttft_str} ms")
    print(f"  Session JCT mean/p50/p95: {jct_str}")
    print(f"  Prefix cache hit rate: {f'{100*cache_hit_rate:.1f}%' if cache_hit_rate is not None else 'N/A'}")
    if struct_rate is not None:
        sem_s = f"{100*sem_rate:.1f}%" if sem_rate is not None else "N/A"
        hol_s = f"{100*hollow_rate:.1f}%" if hollow_rate is not None else "N/A"
        print(f"  Two-Axis Gate: structural={100*struct_rate:.1f}% | semantic={sem_s} | hollow_rescue={hol_s}")


# --- CLI & OFFLINE CHECK (Boilerplate Plumbing — Skim Only) ---

def _run_offline_check() -> None:
    # 1. SSE parsing checks
    assert parse_sse_delta("") is None
    assert parse_sse_delta("data: [DONE]") is None
    assert parse_sse_delta("data: {broken json") is None
    assert parse_sse_delta('data: {"choices": [], "usage": {"prompt_tokens": 10}}') is None
    assert parse_sse_delta('data: {"choices": null}') is None
    assert parse_sse_delta('data: {"choices": [{"delta": {"content": "hello"}}]}') == "hello"

    # 2. Timing math checks
    ttft, tpot, total = compute_timings(10.0, 10.25, 10.385, 10)  # 250ms TTFT, 9 gaps of 15ms
    assert abs(ttft - 250.0) < 1e-6 and abs(tpot - 15.0) < 1e-6 and abs(total - 385.0) < 1e-6
    assert compute_timings(10.0, None, 10.5, 0) == (None, None, 500.0)
    assert compute_timings(10.0, 10.1, 10.1, 1)[1] is None  # 1 chunk -> no ZeroDivisionError!

    # 3. Prometheus scraping checks (plain + labeled lines + comments)
    sample = (
        "# HELP vllm:prefix_cache_hits_total Cache hits\n"
        "mock_prefix_cache_hits_total 14\n"
        'vllm:prefix_cache_hits_total{engine="0",model_name="Qwen"} 4200.5\n'
    )
    assert parse_prometheus_metric(sample, "mock_prefix_cache_hits_total") == 14.0
    assert parse_prometheus_metric(sample, "vllm:prefix_cache_hits_total") == 4200.5
    assert parse_prometheus_metric(sample, "does_not_exist") is None

    # 4. Usage parsing incl. per-request cached tokens, and run-relative timestamps
    full = 'data: {"choices": [], "usage": {"prompt_tokens": 3000, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 2900}}}'
    assert _extract_usage(full) == (3000, 40, 2900)
    assert _extract_usage('data: {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}') == (5, 1, None)
    assert _extract_usage("data: [DONE]") == (None, None, None)
    assert _offsets(100.0, start_s=100.25, end_s=None) == {"start_s": 0.25, "end_s": None}

    # 5. Session JCT aggregation checks (excludes failed sessions)
    def _mk(sid: int, turn: int, ok: bool, sub: float, end: float) -> RequestResult:
        return RequestResult(f"s{sid}_t{turn}", sid, turn, ok, 200 if ok else 500, None, None, None, 0.0, 0, None, None, "", None, None, None, sub, sub, None, end)

    jct_rows = [
        _mk(0, 0, True, 0.0, 2.0), _mk(0, 1, True, 2.0, 5.0),   # session 0 JCT = 5.0s
        _mk(1, 0, True, 1.0, 4.0), _mk(1, 1, True, 4.0, 11.0),  # session 1 JCT = 10.0s
        _mk(2, 0, True, 0.0, 1.0), _mk(2, 1, False, 1.0, 1.1),  # failed turn -> excluded!
    ]
    j_mean, j_p50, j_p95 = compute_session_jct_stats(jct_rows)
    assert j_mean == 7.5 and j_p50 == 7.5 and j_p95 == 9.75, f"Unexpected JCT stats: {(j_mean, j_p50, j_p95)}"

    print("ALL BENCH OFFLINE CHECKS PASSED!")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Tyranid async streaming benchmark client")
    p.add_argument("--check", action="store_true", help="Run offline unit tests on TODO blanks")
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Server base URL")
    p.add_argument("--run-id", default="local_test", help="Output filename prefix under results/")
    p.add_argument("--engine", default="mock", help="Engine label (mock, vllm, sglang)")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="Model name sent in API payload")
    p.add_argument("--precision", default="fp16", help="Precision label (fp16, fp8, int4)")
    p.add_argument("--mode", choices=["load", "eval"], default="load")
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--sabotage", action="store_true", help="Break prefix caching with leading timestamp")
    p.add_argument("--strict-json", action="store_true", help="Enforce TOOL_CALL_SCHEMA via response_format")
    p.add_argument("--grammar-backend", default="none", help="Grammar backend label (none, xgrammar, outlines, llguidance)")
    p.add_argument("--out-dir", default="results")
    cli_args = p.parse_args()

    if cli_args.check:
        _run_offline_check()
    else:
        asyncio.run(run_benchmark(cli_args))
