"""Tyranid Module 4: A1 Inference Scoreboard & Waterfall Charts.

Reads any results folder (*_meta.json, *.jsonl, *_timeline.jsonl) read-only and outputs:
  - Terminal table + scoreboard.md + scoreboard.csv
  - latency_waterfall.png (TTFT p50 vs p99 across runs)
  - kv_timeline.png       (KV-cache utilization over wall-clock time)

Offline check (0 installs):   python3 scoreboard.py --check
Run on T4 Stage 0a logs:      .venv/bin/python scoreboard.py --dir results/2026-12-08_T4_vram9.4g
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from workload import check_schema_validity

COLUMNS = [
    ("group_id", "Run"),
    ("mode", "Mode"),
    ("n_runs", "N"),
    ("engine", "Engine"),
    ("precision", "Prec"),
    ("grammar_backend", "Grammar"),
    ("sabotage", "Sab"),
    ("wall_time_s", "Wall(s)"),
    ("jct_mean_s", "JCT mean"),
    ("jct_p95_s", "JCT p95"),
    ("out_tok_s", "Out tok/s"),
    ("ttft_p50_ms", "TTFT p50"),
    ("ttft_p99_ms", "TTFT p99"),
    ("tpot_p50_ms", "TPOT p50"),
    ("tok_hit_pct", "TokHit%"),
    ("peak_kv_pct", "PeakKV%"),
    ("usd_per_1m_tok", "$/1M tok"),
    ("struct_pct", "Struct%"),
    ("sem_pct", "Sem%"),
    ("hollow_pct", "Hollow%"),
    ("error_requests", "Err"),
]

NUMERIC_MEAN_FIELDS = [
    "wall_time_s",
    "jct_mean_s",
    "jct_p95_s",
    "out_tok_s",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tok_hit_pct",
    "peak_kv_pct",
    "usd_per_1m_tok",
    "struct_pct",
    "sem_pct",
    "hollow_pct",
]


# --- YOUR 3 INTERVIEW-CRITICAL BLANKS (Level 1) ---

def compute_cost_per_1m_tokens(
    wall_s: float,
    total_tokens: int,
    gpu_usd_per_hr: float,
) -> float | None:
    """Compute $/1M total tokens (prompt + completion) from wall time and GPU hourly price.

    Example: 360s (0.1 hr) at $0.35/hr = $0.035; for 500,000 tokens (0.5M) -> $0.0700 / 1M tok.
    """
    if wall_s <= 0 or total_tokens <= 0 or gpu_usd_per_hr < 0:
        return None
    run_cost_usd = (wall_s / 3600.0) * gpu_usd_per_hr
    return round(run_cost_usd / (total_tokens / 1_000_000.0), 4)


def aggregate_row_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute token totals, apples-to-apples tok_hit_pct, and Two-Axis Hollow Rescue rates.

    Works on BOTH new Stage 0b logs AND legacy Stage 0a logs (which lack `structural_valid`):
    when `structural_valid` is missing/None on an `ok` row, backfill via check_schema_validity().
    """
    ok_rows = [r for r in rows if r.get("ok")]
    prompt_tokens = sum(r["prompt_tokens"] for r in ok_rows if r.get("prompt_tokens"))
    completion_tokens = sum(r["completion_tokens"] for r in ok_rows if r.get("completion_tokens"))

    cache_pairs = [
        (r["cached_tokens"], r["prompt_tokens"])
        for r in ok_rows
        if r.get("cached_tokens") is not None and r.get("prompt_tokens")
    ]
    tok_hit_pct = (
        round(100.0 * sum(c for c, _ in cache_pairs) / sum(p for _, p in cache_pairs), 1)
        if cache_pairs else None
    )

    axis_pairs: list[tuple[bool, bool | None]] = []
    for r in ok_rows:
        s_ok = r.get("structural_valid")
        if s_ok is None:
            s_ok = check_schema_validity(r.get("raw_text"))[0]
        axis_pairs.append((bool(s_ok), r.get("eval_pass")))

    struct_pct = (
        round(100.0 * sum(1 for s_ok, _ in axis_pairs if s_ok) / len(axis_pairs), 1)
        if axis_pairs else None
    )
    graded = [(s_ok, ep) for s_ok, ep in axis_pairs if ep is not None]
    sem_pct = round(100.0 * sum(1 for _, ep in graded if ep) / len(graded), 1) if graded else None
    hollow_pct = (
        round(100.0 * sum(1 for s_ok, ep in graded if s_ok and not ep) / len(graded), 1)
        if graded else None
    )

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tok_hit_pct": tok_hit_pct,
        "struct_pct": struct_pct,
        "sem_pct": sem_pct,
        "hollow_pct": hollow_pct,
    }


def average_numeric(values: list[float | None]) -> float | None:
    """Return the mean of non-None values rounded to 2 decimals, or None if no valid values exist."""
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 2)


# --- LOADING, GROUPING & OUTPUT PLUMBING (Skim Only) ---

def _base_run_id(run_id: str) -> str:
    """Collapse repeat suffixes like sglang_p1_clean_1 / _2 into sglang_p1_clean."""
    return re.sub(r"_\d+$", "", run_id)


def compute_session_jct_from_rows(rows: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Backfill (jct_mean_s, jct_p95_s) from raw .jsonl rows so legacy runs also get JCT metrics."""
    by_sess: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        sid = r.get("session_id")
        if sid is not None:
            by_sess[sid].append(r)

    jcts: list[float] = []
    for group in by_sess.values():
        if not group or not all(r.get("ok") and r.get("submit_s") is not None and r.get("end_s") is not None for r in group):
            continue
        start = min(float(r["submit_s"]) for r in group)
        end = max(float(r["end_s"]) for r in group)
        jcts.append(max(0.0, end - start))

    if not jcts:
        return (None, None)

    jcts.sort()
    n = len(jcts)
    idx = 0.95 * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    p95 = jcts[lo] + (idx - lo) * (jcts[hi] - jcts[lo])
    return (round(sum(jcts) / n, 2), round(p95, 2))


def load_run_record(meta_path: Path, gpu_usd_per_hr: float) -> dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    jsonl_path = Path(str(meta_path).replace("_meta.json", ".jsonl"))
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    agg = aggregate_row_metrics(rows)

    wall_s = float(meta.get("wall_time_s") or 0.0)
    total_tokens = agg["prompt_tokens"] + agg["completion_tokens"]
    out_tok_s = round(agg["completion_tokens"] / wall_s, 1) if wall_s > 0 and agg["completion_tokens"] > 0 else None
    peak_kv_raw = meta.get("peak_kv_cache_pct")
    peak_kv_pct = round(float(peak_kv_raw) * 100.0, 1) if peak_kv_raw is not None else None
    jct_mean = meta.get("session_jct_mean_s")
    jct_p95 = meta.get("session_jct_p95_s")
    if jct_mean is None or jct_p95 is None:
        bf_mean, bf_p95 = compute_session_jct_from_rows(rows)
        if jct_mean is None:
            jct_mean = bf_mean
        if jct_p95 is None:
            jct_p95 = bf_p95

    return {
        "run_id": meta["run_id"],
        "group_id": _base_run_id(meta["run_id"]),
        "mode": meta.get("mode", "load"),
        "engine": meta.get("engine", "?"),
        "precision": meta.get("precision", "?"),
        "grammar_backend": meta.get("grammar_backend") or ("strict" if meta.get("strict_json") else "none"),
        "sabotage": "yes" if meta.get("sabotage") else "no",
        "wall_time_s": round(wall_s, 1),
        "jct_mean_s": round(float(jct_mean), 2) if jct_mean is not None else None,
        "jct_p95_s": round(float(jct_p95), 2) if jct_p95 is not None else None,
        "out_tok_s": out_tok_s,
        "ttft_p50_ms": meta.get("ttft_p50_ms"),
        "ttft_p99_ms": meta.get("ttft_p99_ms"),
        "tpot_p50_ms": meta.get("tpot_p50_ms"),
        "tok_hit_pct": agg["tok_hit_pct"],
        "peak_kv_pct": peak_kv_pct,
        "usd_per_1m_tok": compute_cost_per_1m_tokens(wall_s, total_tokens, gpu_usd_per_hr),
        "struct_pct": agg["struct_pct"],
        "sem_pct": agg["sem_pct"],
        "hollow_pct": agg["hollow_pct"],
        "error_requests": int(meta.get("error_requests") or 0),
        "_timeline_path": Path(str(meta_path).replace("_meta.json", "_timeline.jsonl")),
    }


def group_records(records: list[dict[str, Any]], raw_runs: bool) -> list[dict[str, Any]]:
    if raw_runs:
        return [{**r, "group_id": r["run_id"], "n_runs": 1} for r in records]

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        buckets[r["group_id"]].append(r)

    grouped: list[dict[str, Any]] = []
    for gid, items in buckets.items():
        first = items[0]
        row: dict[str, Any] = {
            "group_id": gid,
            "mode": first["mode"],
            "n_runs": len(items),
            "engine": first["engine"],
            "precision": first["precision"],
            "grammar_backend": first["grammar_backend"],
            "sabotage": first["sabotage"],
            "error_requests": sum(i["error_requests"] for i in items),
            "_timeline_path": first["_timeline_path"],
        }
        for field in NUMERIC_MEAN_FIELDS:
            avg = average_numeric([i[field] for i in items])
            if field == "usd_per_1m_tok" and avg is not None:
                # Preserve 4 decimal places for small $/1M token numbers
                vals = [i[field] for i in items if i[field] is not None]
                avg = round(sum(vals) / len(vals), 4)
            row[field] = avg
        grouped.append(row)
    return grouped


def _fmt(val: Any) -> str:
    return "N/A" if val is None else str(val)


def render_markdown(rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "| " + " | ".join("---:" if i >= 7 else ":---" for i in range(len(COLUMNS))) + " |"
    body = [
        "| " + " | ".join(_fmt(r.get(key)) for key, _ in COLUMNS) + " |"
        for r in rows
    ]
    return "\n".join([header, sep, *body]) + "\n"


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([key for key, _ in COLUMNS])
        for r in rows:
            writer.writerow([r.get(key) for key, _ in COLUMNS])


def render_charts(rows: list[dict[str, Any]], out_dir: Path) -> None:
    load_rows = [r for r in rows if r.get("mode") == "load"] or rows
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Chart 1: TTFT p50 vs p99 Waterfall Bar Chart (load runs only so concurrency is apples-to-apples)
    labels = [r["group_id"] for r in load_rows]
    p50s = [r["ttft_p50_ms"] or 0.0 for r in load_rows]
    p99s = [r["ttft_p99_ms"] or 0.0 for r in load_rows]
    x = list(range(len(labels)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.6), 4.8))
    ax.bar([i - width / 2 for i in x], p50s, width, label="TTFT p50 (ms)", color="#38bdf8")
    ax.bar([i + width / 2 for i in x], p99s, width, label="TTFT p99 (ms)", color="#f97316")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Tyranid TTFT Latency Waterfall (p50 vs p99)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "latency_waterfall.png", dpi=150)
    plt.close(fig)

    # Chart 2: KV-Cache Occupancy Timeline (from *_timeline.jsonl)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plotted = 0
    for r in load_rows:
        tpath: Path = r["_timeline_path"]
        if not tpath.exists():
            continue
        samples = [json.loads(l) for l in tpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        ts = [s["t_s"] for s in samples if s.get("kv_cache_pct") is not None]
        kvs = [float(s["kv_cache_pct"]) * 100.0 for s in samples if s.get("kv_cache_pct") is not None]
        if ts:
            ax.plot(ts, kvs, label=r["group_id"], linewidth=2.0)
            plotted += 1
    if plotted:
        ax.set_xlabel("Wall-Clock Time (s)")
        ax.set_ylabel("KV-Cache Occupancy (%)")
        ax.set_title("KV-Cache Memory Pressure Over Time")
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "kv_timeline.png", dpi=150)
    plt.close(fig)


# --- OFFLINE SELF-TEST & CLI ---

def _run_offline_check() -> None:
    # 1. Unit economics checks
    assert compute_cost_per_1m_tokens(360.0, 500_000, 0.35) == 0.07
    assert compute_cost_per_1m_tokens(0.0, 100_000, 0.35) is None
    assert compute_cost_per_1m_tokens(10.0, 0, 0.35) is None
    assert compute_cost_per_1m_tokens(10.0, 100_000, -1.0) is None

    # 2. Apples-to-apples hit rate + Two-Axis Hollow Rescue + legacy backfill
    valid_json = json.dumps({
        "tool_name": "fetch_logs",
        "arguments": {"service": "llm-gateway", "region": "ap-southeast-1", "window_minutes": 15, "threshold": None},
        "reasoning_steps": ["Check logs."],
        "priority": 2,
        "requires_approval": False,
    })
    sample_rows = [
        # Row 1: legacy row (no structural_valid key!) -> must backfill True; eval_pass True -> NOT hollow
        {"ok": True, "prompt_tokens": 1000, "completion_tokens": 50, "cached_tokens": 800, "raw_text": valid_json, "eval_pass": True},
        # Row 2: structurally valid, semantically FAILED -> HOLLOW RESCUE!
        {"ok": True, "prompt_tokens": 1000, "completion_tokens": 50, "cached_tokens": 200, "raw_text": valid_json, "structural_valid": True, "eval_pass": False},
        # Row 3: structurally invalid (legacy backfill -> False) and failed eval
        {"ok": True, "prompt_tokens": 500, "completion_tokens": 20, "cached_tokens": None, "raw_text": "{broken", "eval_pass": False},
        # Row 4: HTTP error row -> must be ignored by ok_rows metrics
        {"ok": False, "prompt_tokens": None, "completion_tokens": None, "cached_tokens": None, "raw_text": "", "eval_pass": None},
    ]
    agg = aggregate_row_metrics(sample_rows)
    assert agg["prompt_tokens"] == 2500 and agg["completion_tokens"] == 120
    # Cached hit rate uses only rows with cached_tokens != None: (800+200) / (1000+1000) = 50.0%
    assert agg["tok_hit_pct"] == 50.0, f"Expected 50.0, got {agg['tok_hit_pct']}"
    # Structural: 2/3 ok rows = 66.7%; Semantic: 1/3 graded = 33.3%; Hollow: 1/3 graded = 33.3%
    assert agg["struct_pct"] == 66.7, f"Expected 66.7, got {agg['struct_pct']}"
    assert agg["sem_pct"] == 33.3, f"Expected 33.3, got {agg['sem_pct']}"
    assert agg["hollow_pct"] == 33.3, f"Expected 33.3, got {agg['hollow_pct']}"

    # Load-only rows (eval_pass is None) -> sem_pct and hollow_pct must be None
    load_agg = aggregate_row_metrics([{"ok": True, "prompt_tokens": 100, "completion_tokens": 10, "cached_tokens": 90, "raw_text": valid_json, "eval_pass": None}])
    assert load_agg["struct_pct"] == 100.0 and load_agg["sem_pct"] is None and load_agg["hollow_pct"] is None

    # 3. Safe repeat-run mean checks
    assert average_numeric([100.0, 200.0]) == 150.0
    assert average_numeric([100.0, None, 200.0]) == 150.0  # None must NOT act as 0!
    assert average_numeric([None, None]) is None
    assert average_numeric([]) is None

    # 4. Legacy JCT backfill check
    jct_sample = [
        {"session_id": 0, "ok": True, "submit_s": 0.0, "end_s": 4.0},
        {"session_id": 0, "ok": True, "submit_s": 4.0, "end_s": 10.0},
        {"session_id": 1, "ok": True, "submit_s": 0.0, "end_s": 20.0},
        {"session_id": 2, "ok": False, "submit_s": 0.0, "end_s": 0.5},
    ]
    assert compute_session_jct_from_rows(jct_sample) == (15.0, 19.5)

    print("ALL SCOREBOARD OFFLINE CHECKS PASSED!")


def main() -> None:
    p = argparse.ArgumentParser(description="Tyranid A1 Inference Scoreboard & Waterfall Charts")
    p.add_argument("--check", action="store_true", help="Run offline unit tests on TODO blanks")
    p.add_argument("--dir", dest="results_dir", default="results/2026-12-08_T4_vram9.4g", help="Results directory")
    p.add_argument("--gpu-usd-hr", type=float, default=0.35, help="Cloud GPU hourly rate for $/1M tok (T4 ~$0.35/hr)")
    p.add_argument("--include-smoke", action="store_true", help="Include *_smoke_* runs in scoreboard")
    p.add_argument("--raw-runs", action="store_true", help="Show individual repeats instead of grouped means")
    p.add_argument("--no-charts", action="store_true", help="Skip generating PNG charts")
    args = p.parse_args()

    if args.check:
        _run_offline_check()
        return

    out_dir = Path(args.results_dir)
    meta_files = sorted(m for m in out_dir.glob("*_meta.json") if not m.name.startswith("trace_"))
    if not args.include_smoke:
        meta_files = [m for m in meta_files if "_smoke_" not in m.name]
    if not meta_files:
        raise SystemExit(f"No *_meta.json files found in {out_dir}")

    records = [load_run_record(m, args.gpu_usd_hr) for m in meta_files]
    summary = group_records(records, raw_runs=args.raw_runs)

    md = render_markdown(summary)
    (out_dir / "scoreboard.md").write_text(md, encoding="utf-8")
    write_csv(summary, out_dir / "scoreboard.csv")
    if not args.no_charts:
        render_charts(summary, out_dir)

    print(md)
    print(f"Saved scoreboard.md, scoreboard.csv" + ("" if args.no_charts else ", latency_waterfall.png, kv_timeline.png") + f" -> {out_dir}")


if __name__ == "__main__":
    main()
