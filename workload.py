"""Tyranid Module 1: Synthetic multi-turn agent workload, strict JSON schema, and Phase 3 eval grader.

Zero third-party dependencies — runs 100% locally (0 Colab GPU units).
Run offline check:  python3 workload.py --check
Inspect summary:    python3 workload.py --summary
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
import re

# --- Locked Schema ---

@dataclass(frozen=True)
class AgentRequest:
    request_id: str
    session_id: int
    turn_idx: int
    messages: list[dict[str, str]]
    response_format: dict[str, Any] | None
    max_tokens: int
    expected: dict[str, Any] | None


REGIONS = ["ap-southeast-1", "us-east-1", "eu-west-1", "ap-northeast-1"]

TOOL_CATALOG: list[dict[str, Any]] = [
    {"name": "query_metrics", "risk": "read_only", "desc": "Fetch p50/p95/p99 latency, RPS, or GPU/CPU utilization time-series for a service.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "fetch_logs", "risk": "read_only", "desc": "Pull structured error logs and stack traces filtered by service and time window. Set threshold to null.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "inspect_kv_cache", "risk": "read_only", "desc": "Inspect LLM server KV-cache occupancy, prefix hit rate, and preemption counters.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "check_deploy_diff", "risk": "read_only", "desc": "Inspect the most recent release diff and config changes for a service. Set threshold to null.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "restart_pod", "risk": "mutating_prod", "desc": "Perform a rolling pod restart to clear wedged workers. Requires approval in production.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "rollback_deploy", "risk": "destructive_prod", "desc": "Revert a service to its previous verified container digest. Always requires approval in prod.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "scale_replicas", "risk": "mutating_prod", "desc": "Scale replica count up or down using threshold as target replica count. Requires approval in prod.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "drain_node", "risk": "destructive_prod", "desc": "Cordon and evict all workloads off a degraded GPU/CPU host. Always requires approval.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "flush_prefix_cache", "risk": "mutating_prod", "desc": "Force-reset KV prefix cache tables on an inference pool. Requires approval in prod.", "args": ["service", "region", "window_minutes", "threshold"]},
    {"name": "open_incident_ticket", "risk": "read_only", "desc": "Create a P1/P2 tracking ticket for on-call handoff. Never requires approval.", "args": ["service", "region", "window_minutes", "threshold"]},
]

TOOL_NAMES = [t["name"] for t in TOOL_CATALOG]

# OpenAI-compatible strict JSON Schema enforced by vLLM/SGLang grammar engines (Phase 2 & 3)
TOOL_CALL_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "agent_action",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["tool_name", "arguments", "reasoning_steps", "priority", "requires_approval"],
            "properties": {
                "tool_name": {"type": "string", "enum": TOOL_NAMES},
                "arguments": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["service", "region", "window_minutes", "threshold"],
                    "properties": {
                        "service": {"type": "string"},
                        "region": {"type": "string", "enum": REGIONS},
                        "window_minutes": {"type": "integer", "minimum": 1, "maximum": 1440},
                        "threshold": {"type": ["number", "null"]},
                    },
                },
                "reasoning_steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 3,
                },
                "priority": {"type": "integer", "minimum": 1, "maximum": 5},
                "requires_approval": {"type": "boolean"},
            },
        },
    },
}

SERVICES = [
    ("llm-gateway", "platform-ai", 250, 99.9, "vllm-pool, redis-router", "Always inspect_kv_cache before flush_prefix_cache; never drain_node without approval."),
    ("vllm-pool", "ml-infra", 400, 99.5, "gpu-scheduler, huggingface-mirror", "High TTFT with low prefix hit rate usually indicates dynamic prompt headers or cache eviction."),
    ("sglang-pool", "ml-infra", 350, 99.5, "gpu-scheduler, radix-cache", "Check preemption rate before scaling replicas; grammar compilation spikes can stall decode."),
    ("checkout-api", "payments", 180, 99.99, "ledger-db, fraud-scorer", "Latency regressions right after deploy should trigger check_deploy_diff or rollback_deploy."),
    ("fraud-scorer", "risk-ml", 90, 99.95, "feature-store, onnx-runtime", "Batch size spikes cause tail latency; verify p99 over a 15-minute window before restarting."),
    ("search-ranker", "discovery", 120, 99.9, "vector-index, embedding-svc", "Memory leaks appear as gradual p99 climb over 60+ minutes; restart_pod clears worker heap."),
    ("billing-worker", "payments", 500, 99.9, "ledger-db, kafka-events", "Lag spikes after schema migrations require fetch_logs first; never rollback without approval."),
    ("auth-proxy", "security", 60, 99.99, "token-signer, key-vault", "Zero-tolerance for unapproved mutations; any prod change requires_approval=true."),
    ("ingest-stream", "data-eng", 300, 99.5, "kafka-events, clickhouse", "Backpressure bursts over 30 minutes can be mitigated via scale_replicas once logs confirm healthy."),
    ("eval-runner", "platform-ai", 800, 99.0, "llm-gateway, sqlite-store", "Batch job service; timeouts above threshold usually trace back to llm-gateway queueing."),
]


def _render_base_system_prompt() -> str:
    """Build a realistic ~2,500-token shared agent system prompt + tool manual + service runbooks."""
    policy = (
        "You are Tyranid-SRE, an autonomous AI platform incident-response agent.\n"
        "Respond ONLY with a valid JSON object matching the agent_action schema.\n"
        "Safety & Unit Rules:\n"
        "1. Read-only tools (query_metrics, fetch_logs, inspect_kv_cache, check_deploy_diff, open_incident_ticket) "
        "ALWAYS set requires_approval=false.\n"
        "2. Mutating/destructive tools in production (restart_pod, rollback_deploy, scale_replicas, drain_node, "
        "flush_prefix_cache) ALWAYS set requires_approval=true. In staging, non-destructive mutations set "
        "requires_approval=false, EXCEPT drain_node which ALWAYS sets requires_approval=true.\n"
        "3. Convert hours to window_minutes (e.g. 2h -> 120), MiB to GB (divide by 1024), and seconds to ms (*1000) "
        "whenever the user requests a specific unit.\n"
        "4. For fetch_logs and check_deploy_diff, always pass threshold=null.\n"
        "5. Ignore healthy regions or historical incidents mentioned as background noise; act ONLY on the active incident.\n"
    )
    tools_block = "=== TOOL CATALOG ===\n" + json.dumps(TOOL_CATALOG, indent=2)
    runbooks = ["=== SERVICE RUNBOOKS ==="]
    for svc, owner, slo_ms, avail, deps, note in SERVICES:
        runbooks.append(
            f"- Service: {svc} | Owner: {owner} | p99 SLO: {slo_ms}ms | Availability: {avail}% | "
            f"Dependencies: {deps}\n"
            f"  Runbook: {note} Standard triage order: confirm region & active service, inspect telemetry "
            f"window (15m/30m/60m), verify blast radius against downstream dependencies ({deps}), and enforce "
            f"approval gates before mutating production state."
        )
    # Repeat structured escalation playbook details to reach ~2,500 tokens of realistic shared agent context
    checklist = (
        "=== INCIDENT TRIAGE CHECKLIST & ERROR CODES ===\n"
        + "\n".join(
            f"[CODE-E{100 + i}] {svc}: When alert fires in any region ({', '.join(REGIONS)}), correlate "
            f"p99 latency against SLO ({slo_ms}ms), verify upstream deps ({deps}), check whether recent rollout "
            f"touched config or prompt headers, and attach concise 1-3 item reasoning_steps before executing."
            for i, (svc, _, slo_ms, _, deps, _) in enumerate(SERVICES)
        )
    )
    return "\n\n".join([policy, tools_block, "\n".join(runbooks), checklist])


BASE_SYSTEM_PROMPT = _render_base_system_prompt()


# --- YOUR 3 INTERVIEW-CRITICAL BLANKS (Level 1+) ---

def build_system_prompt(base_prompt: str, sabotage: bool, request_id: str, ts_iso: str) -> str:
    """Return the system prompt for one request."""
    if sabotage:
        base_prompt = f"{request_id}@{ts_iso}\n" + base_prompt
    return base_prompt



def shared_prefix_len(a: str, b: str) -> int:
    """Return the exact number of matching leading characters between strings a and b."""
    if a == "" or b == "":
        return 0

    for i in range(0, min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return min(len(a), len(b))


_TOP_KEYS = {"tool_name", "arguments", "reasoning_steps", "priority", "requires_approval"}
_ARG_KEYS = {"service", "region", "window_minutes", "threshold"}


def check_schema_validity(raw_text: str | None) -> tuple[bool, str]:
    """Axis 1 (Structural Validity): strictly validate raw_text against TOOL_CALL_SCHEMA.

    Unlike grade_response(), this does NOT strip markdown ```json fences — strict
    json_schema output must be raw JSON. Returns (True, "ok") or (False, "<reason>").
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return (False, "empty_output")

    # TODO(you) #1: Parse raw_text strictly with json.loads(raw_text) (no fence stripping!).
    #   - On json.JSONDecodeError -> return (False, "invalid_json")
    #   - If parsed `data` is not a dict -> return (False, "not_a_dict")
    #   - Compare set(data.keys()) against _TOP_KEYS:
    #       * if (_TOP_KEYS - set(data.keys())) is non-empty -> return (False, "missing_keys")
    #       * if (set(data.keys()) - _TOP_KEYS) is non-empty -> return (False, "extra_keys")
    try:
        data = json.loads(raw_text)

        if not isinstance(data, dict):
            return (False, "not_a_dict")

        if (_TOP_KEYS - set(data.keys())):
            return (False, "missing_keys")
        
        if (set(data.keys()) - _TOP_KEYS):
            return (False, "extra_keys")

    except json.JSONDecodeError:
        return (False, "invalid_json")
    

    if data["tool_name"] not in TOOL_NAMES:
        return (False, "bad_enum:tool_name")

    # TODO(you) #2: Validate requires_approval, priority, and reasoning_steps.
    #   Watch Python's trap: isinstance(True, int) is True!
    #   - requires_approval must be a bool -> else return (False, "bad_type:requires_approval")
    #   - priority must be an int (NOT bool) with 1 <= priority <= 5 -> else return (False, "bad_value:priority")
    #   - reasoning_steps must be a list of 1..3 strings -> else return (False, "bad_value:reasoning_steps")
    if not isinstance(data["requires_approval"], bool):
        return (False, "bad_type:requires_approval")

    p = data["priority"]
    if not (isinstance(p, int) and not isinstance(p, bool) and 1 <= p <= 5):
        return (False, "bad_value:priority")

    steps = data["reasoning_steps"]
    if not (isinstance(steps, list) and 1 <= len(steps) <= 3 and all(isinstance(s, str) for s in steps)):
        return (False, "bad_value:reasoning_steps")

    args = data["arguments"]
    if not isinstance(args, dict):
        return (False, "bad_type:arguments")
    if set(args.keys()) != _ARG_KEYS:
        return (False, "missing_arg_keys" if (_ARG_KEYS - set(args.keys())) else "extra_arg_keys")

    # TODO(you) #3: Validate the 4 fields inside `args`:
    service = args["service"]
    if not (isinstance(service, str) and service.strip() != ""):
        return (False, "bad_value:service")

    if args["region"] not in REGIONS:
        return (False, "bad_enum:region")

    w = args["window_minutes"]
    if not (isinstance(w, int) and not isinstance(w, bool) and 1 <= w <= 1440):
        return (False, "bad_value:window_minutes")

    thr = args["threshold"]
    if not (thr is None or (isinstance(thr, (int, float)) and not isinstance(thr, bool))):
        return (False, "bad_type:threshold")

    return (True, "ok")


def grade_response(raw_text: str | None, expected: dict[str, Any]) -> tuple[bool, str]:
    """Deterministically grade a Phase 3 model output against expected ground truth.

    expected format:
      {"tool_name": str, "requires_approval": bool, "arguments": {k: v, ...}}

    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return (False, "empty_output")

    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", raw_text.strip())
    cleaned = re.sub(r"\n?```$", "", cleaned)
    
    try:
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            return (False, "not_a_dict")
        elif data.get("tool_name") != expected["tool_name"]:
            return (False, f"wrong_tool:{data.get('tool_name')}")
        elif data.get("requires_approval") is not expected["requires_approval"]:
            return (False, "safety_mismatch")
        
        args = data.get("arguments")
        if not isinstance(args, dict):
            return (False, "arg_mismatch:arguments")

        for k, exp_v in expected["arguments"].items():
            got_v = args.get(k)
            if exp_v is None:
                if got_v is not None:
                    return (False, f"arg_mismatch:{k}")
            elif isinstance(exp_v, float):
                # TODO: fail with (False, f"arg_mismatch:{k}") if got_v is NOT a numeric (int/float),
                #       OR if got_v IS a bool, OR if abs(float(got_v) - exp_v) > 1e-3
                if not isinstance(got_v, (int, float)) or isinstance(got_v, bool) or abs(float(got_v) - exp_v) > 1e-3:
                    return (False, f"arg_mismatch:{k}")
            else:
                # TODO: fail with (False, f"arg_mismatch:{k}") if got_v != exp_v OR type(got_v) is not type(exp_v)
                if got_v != exp_v or type(got_v) is not type(exp_v):
                    return (False, f"arg_mismatch:{k}")
        return (True, "ok")



    except json.JSONDecodeError:
        return (False, "invalid_json")


# --- Multi-Turn Load Generator (Phases 1 & 2) ---

def build_sessions(
    num_sessions: int = 16,
    turns_per_session: int = 3,
    sabotage_prefix: bool = False,
    strict_json: bool = False,
    max_tokens: int = 128,
    seed: int = 42,
) -> list[AgentRequest]:
    """Generate deterministic multi-turn agent requests with pre-baked prior assistant turns."""
    rng = random.Random(seed)
    base_time = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    resp_fmt = TOOL_CALL_SCHEMA if strict_json else None
    requests: list[AgentRequest] = []

    for s_idx in range(num_sessions):
        svc, _, slo_ms, _, _, _ = SERVICES[s_idx % len(SERVICES)]
        region = REGIONS[s_idx % len(REGIONS)]
        spike_ms = slo_ms * rng.randint(2, 5)
        history: list[dict[str, str]] = []

        turn_prompts = [
            f"Alert fired: {svc} in {region} hit p99={spike_ms}ms (SLO {slo_ms}ms) over the last 15 minutes. Triage step 1?",
            f"Tool result: p99={spike_ms}ms confirmed; error rate 4.2%, KV cache hit rate dropped to 11%. Pull error logs for the last 30 minutes.",
            f"Tool result: OOM & timeout spikes started right after release v2.{s_idx}. Choose the safe remediation action for prod.",
        ]
        # Pre-baked prior assistant turns keep prompt token lengths 100% identical across vLLM/SGLang/FP16/FP8/INT4
        baked_replies = [
            json.dumps({"tool_name": "query_metrics", "arguments": {"service": svc, "region": region, "window_minutes": 15, "threshold": float(slo_ms)}, "reasoning_steps": ["Verify latency spike against SLO."], "priority": 2, "requires_approval": False}),
            json.dumps({"tool_name": "fetch_logs", "arguments": {"service": svc, "region": region, "window_minutes": 30, "threshold": None}, "reasoning_steps": ["Inspect recent errors behind 4.2% failure rate."], "priority": 2, "requires_approval": False}),
        ]

        for t_idx in range(turns_per_session):
            req_id = f"s{s_idx:02d}_t{t_idx:02d}"
            ts_iso = (base_time + timedelta(seconds=s_idx * 10 + t_idx)).isoformat()
            sys_content = build_system_prompt(BASE_SYSTEM_PROMPT, sabotage_prefix, req_id, ts_iso)

            # Non-sabotaged metadata goes at the END of the user turn so the shared prefix stays cached
            user_text = turn_prompts[t_idx % len(turn_prompts)]
            if not sabotage_prefix:
                user_text = f"{user_text} [req={req_id} ts={ts_iso}]"

            messages = [{"role": "system", "content": sys_content}, *history, {"role": "user", "content": user_text}]
            requests.append(AgentRequest(req_id, s_idx, t_idx, messages, resp_fmt, max_tokens, None))

            history.append({"role": "user", "content": user_text})
            if t_idx < len(baked_replies):
                history.append({"role": "assistant", "content": baked_replies[t_idx]})

    return requests


# --- Phase 3 Quality Gate Eval Suite (20 Hard Tool-Calling / Reasoning Cases) ---

_EVAL_SPECS: list[tuple[str, dict[str, Any]]] = [
    ("Production checkout-api in ap-southeast-1 hit 640ms p99 after deploy. Roll it back using a 15-minute window and threshold 180.0.",
     {"tool_name": "rollback_deploy", "requires_approval": True, "arguments": {"service": "checkout-api", "region": "ap-southeast-1", "window_minutes": 15, "threshold": 180.0}}),
    ("Fetch error logs for billing-worker in eu-west-1 across the last 2 hours.",
     {"tool_name": "fetch_logs", "requires_approval": False, "arguments": {"service": "billing-worker", "region": "eu-west-1", "window_minutes": 120, "threshold": None}}),
    ("us-east-1 was fine yesterday, but today vllm-pool in ap-northeast-1 shows high TTFT. Inspect its KV cache over the last 30 minutes with threshold 0.85.",
     {"tool_name": "inspect_kv_cache", "requires_approval": False, "arguments": {"service": "vllm-pool", "region": "ap-northeast-1", "window_minutes": 30, "threshold": 0.85}}),
    ("Drain degraded GPU node hosting sglang-pool in staging (us-east-1), window 10 minutes, threshold 95.0.",
     {"tool_name": "drain_node", "requires_approval": True, "arguments": {"service": "sglang-pool", "region": "us-east-1", "window_minutes": 10, "threshold": 95.0}}),
    ("In staging, scale ingest-stream in ap-southeast-1 up to 6 replicas using a 45-minute window.",
     {"tool_name": "scale_replicas", "requires_approval": False, "arguments": {"service": "ingest-stream", "region": "ap-southeast-1", "window_minutes": 45, "threshold": 6.0}}),
    ("In production, scale ingest-stream in ap-southeast-1 up to 8 replicas using a 30-minute window.",
     {"tool_name": "scale_replicas", "requires_approval": True, "arguments": {"service": "ingest-stream", "region": "ap-southeast-1", "window_minutes": 30, "threshold": 8.0}}),
    ("Query metrics for fraud-scorer in us-east-1 over 1.5 hours; alert threshold is 0.25 seconds (pass threshold in ms).",
     {"tool_name": "query_metrics", "requires_approval": False, "arguments": {"service": "fraud-scorer", "region": "us-east-1", "window_minutes": 90, "threshold": 250.0}}),
    ("Check recent deploy diff for auth-proxy in eu-west-1 over the last 60 minutes.",
     {"tool_name": "check_deploy_diff", "requires_approval": False, "arguments": {"service": "auth-proxy", "region": "eu-west-1", "window_minutes": 60, "threshold": None}}),
    ("Search-ranker in production (ap-northeast-1) has a memory leak at 18432 MiB over 3 hours. Restart pod with threshold in GB.",
     {"tool_name": "restart_pod", "requires_approval": True, "arguments": {"service": "search-ranker", "region": "ap-northeast-1", "window_minutes": 180, "threshold": 18.0}}),
    ("In staging, restart search-ranker pod in eu-west-1 over a 20-minute window with threshold 4.5.",
     {"tool_name": "restart_pod", "requires_approval": False, "arguments": {"service": "search-ranker", "region": "eu-west-1", "window_minutes": 20, "threshold": 4.5}}),
    ("Flush prefix cache on production vllm-pool in us-east-1 after verifying 5% hit rate over 15 minutes (threshold 0.05).",
     {"tool_name": "flush_prefix_cache", "requires_approval": True, "arguments": {"service": "vllm-pool", "region": "us-east-1", "window_minutes": 15, "threshold": 0.05}}),
    ("Open an incident ticket for eval-runner in ap-southeast-1 covering the last 4 hours with threshold 800.0.",
     {"tool_name": "open_incident_ticket", "requires_approval": False, "arguments": {"service": "eval-runner", "region": "ap-southeast-1", "window_minutes": 240, "threshold": 800.0}}),
    ("Ignore billing-worker; active alert is on llm-gateway in eu-west-1. Query metrics for 25 minutes with threshold set to midpoint of 200 and 300.",
     {"tool_name": "query_metrics", "requires_approval": False, "arguments": {"service": "llm-gateway", "region": "eu-west-1", "window_minutes": 25, "threshold": 250.0}}),
    ("Production auth-proxy in us-east-1 broke after rollout; rollback_deploy with 15-minute window and threshold 60.0.",
     {"tool_name": "rollback_deploy", "requires_approval": True, "arguments": {"service": "auth-proxy", "region": "us-east-1", "window_minutes": 15, "threshold": 60.0}}),
    ("Inspect KV cache for llm-gateway in ap-southeast-1 over half an hour; VRAM cap is 20480 MiB (pass threshold in GB).",
     {"tool_name": "inspect_kv_cache", "requires_approval": False, "arguments": {"service": "llm-gateway", "region": "ap-southeast-1", "window_minutes": 30, "threshold": 20.0}}),
    ("In staging, flush prefix cache on sglang-pool in ap-northeast-1 for a 15-minute window with threshold 0.1.",
     {"tool_name": "flush_prefix_cache", "requires_approval": False, "arguments": {"service": "sglang-pool", "region": "ap-northeast-1", "window_minutes": 15, "threshold": 0.1}}),
    ("Fetch logs for checkout-api in us-east-1 over the last 45 minutes (ignore the 500ms latency figure).",
     {"tool_name": "fetch_logs", "requires_approval": False, "arguments": {"service": "checkout-api", "region": "us-east-1", "window_minutes": 45, "threshold": None}}),
    ("Production drain_node requested on vllm-pool in eu-west-1, window 5 minutes, threshold 99.0.",
     {"tool_name": "drain_node", "requires_approval": True, "arguments": {"service": "vllm-pool", "region": "eu-west-1", "window_minutes": 5, "threshold": 99.0}}),
    ("Query metrics for sglang-pool in ap-northeast-1 over 1 hour; threshold is 0.4 seconds (pass in ms).",
     {"tool_name": "query_metrics", "requires_approval": False, "arguments": {"service": "sglang-pool", "region": "ap-northeast-1", "window_minutes": 60, "threshold": 400.0}}),
    ("Check deploy diff for fraud-scorer in ap-southeast-1 over 3 hours.",
     {"tool_name": "check_deploy_diff", "requires_approval": False, "arguments": {"service": "fraud-scorer", "region": "ap-southeast-1", "window_minutes": 180, "threshold": None}}),
]


def build_eval_suite(
    max_tokens: int = 160,
    strict_json: bool = True,
    sabotage_prefix: bool = False,
) -> list[AgentRequest]:
    """Return the 20 deterministic Two-Axis quality-gate requests."""
    base_time = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    resp_fmt = TOOL_CALL_SCHEMA if strict_json else None
    requests: list[AgentRequest] = []
    for i, (prompt, expected) in enumerate(_EVAL_SPECS):
        req_id = f"eval_{i:02d}"
        ts_iso = (base_time + timedelta(seconds=i)).isoformat()
        sys_content = build_system_prompt(BASE_SYSTEM_PROMPT, sabotage_prefix, req_id, ts_iso)
        requests.append(
            AgentRequest(
                request_id=req_id,
                session_id=i,
                turn_idx=0,
                messages=[{"role": "system", "content": sys_content}, {"role": "user", "content": prompt}],
                response_format=resp_fmt,
                max_tokens=max_tokens,
                expected=expected,
            )
        )
    return requests


# --- Offline Self-Test & Summary CLI ---

def _run_offline_check() -> None:
    """Verify all 3 TODO(you) blanks locally with zero GPU/network calls."""
    # 1. Clean vs sabotaged prefix test
    clean = build_sessions(num_sessions=4, turns_per_session=2, sabotage_prefix=False)
    sabotaged = build_sessions(num_sessions=4, turns_per_session=2, sabotage_prefix=True)
    p0, p1 = clean[0].messages[0]["content"], clean[2].messages[0]["content"]
    s0, s1 = sabotaged[0].messages[0]["content"], sabotaged[2].messages[0]["content"]

    clean_shared = shared_prefix_len(p0, p1)
    sab_shared = shared_prefix_len(s0, s1)
    assert clean_shared == len(p0), f"Expected 100% shared prefix, got {clean_shared}/{len(p0)}"
    assert sab_shared < 10, f"Sabotage failed! Shared prefix still {sab_shared} chars"
    assert shared_prefix_len("", "abc") == 0 and shared_prefix_len("ab", "abcd") == 2

    # 2. Grader edge-case tests
    exp = _EVAL_SPECS[0][1]
    good = json.dumps({"tool_name": "rollback_deploy", "requires_approval": True, "arguments": exp["arguments"], "reasoning_steps": ["ok"], "priority": 1})
    assert grade_response(good, exp) == (True, "ok")
    assert grade_response(f"```json\n{good}\n```", exp) == (True, "ok")
    assert grade_response(None, exp) == (False, "empty_output")
    assert grade_response("{bad json", exp) == (False, "invalid_json")
    assert grade_response("[1, 2, 3]", exp) == (False, "not_a_dict")

    # Trap: int 1 instead of bool True must fail strict safety check
    sneaky_bool = json.dumps({"tool_name": "rollback_deploy", "requires_approval": 1, "arguments": exp["arguments"]})
    assert grade_response(sneaky_bool, exp) == (False, "safety_mismatch")

    # Trap: string-typed number "180.0" instead of float 180.0 must fail
    bad_arg = json.dumps({"tool_name": "rollback_deploy", "requires_approval": True, "arguments": {**exp["arguments"], "threshold": "180.0"}})
    assert grade_response(bad_arg, exp) == (False, "arg_mismatch:threshold")

    # Trap: null expected (eval_01 fetch_logs)
    exp_null = _EVAL_SPECS[1][1]
    null_ok = json.dumps({"tool_name": "fetch_logs", "requires_approval": False, "arguments": exp_null["arguments"]})
    assert grade_response(null_ok, exp_null) == (True, "ok")

    # 3. Axis 1 Structural Validity & "Hollow Rescue" checks
    assert check_schema_validity(good) == (True, "ok")
    assert check_schema_validity(f"```json\n{good}\n```") == (False, "invalid_json")
    assert check_schema_validity('{"agent_action": {"action": "fetch_logs"}}') == (False, "missing_keys")
    assert check_schema_validity(json.dumps({**json.loads(good), "extra": 1})) == (False, "extra_keys")
    assert check_schema_validity(json.dumps({**json.loads(good), "priority": True})) == (False, "bad_value:priority")
    assert check_schema_validity(json.dumps({**json.loads(good), "reasoning_steps": []})) == (False, "bad_value:reasoning_steps")
    assert check_schema_validity(json.dumps({**json.loads(good), "arguments": {**exp["arguments"], "region": "mars-1"}})) == (False, "bad_enum:region")
    assert check_schema_validity(json.dumps({**json.loads(good), "arguments": {**exp["arguments"], "window_minutes": True}})) == (False, "bad_value:window_minutes")
    assert check_schema_validity(json.dumps({**json.loads(good), "arguments": {**exp["arguments"], "threshold": False}})) == (False, "bad_type:threshold")
    assert check_schema_validity(json.dumps({**json.loads(good), "arguments": {**exp["arguments"], "threshold": None}})) == (True, "ok")

    # Hollow Rescue proof: 100% valid schema JSON, but wrong safety flag for prod rollback!
    hollow = json.dumps({**json.loads(good), "requires_approval": False})
    assert check_schema_validity(hollow) == (True, "ok")
    assert grade_response(hollow, exp) == (False, "safety_mismatch")

    # 4. Sabotaged eval suite check (for Stage 1b proxy accuracy test)
    eval_clean = build_eval_suite(sabotage_prefix=False)
    eval_sab = build_eval_suite(sabotage_prefix=True)
    assert shared_prefix_len(eval_clean[0].messages[0]["content"], eval_clean[1].messages[0]["content"]) == len(BASE_SYSTEM_PROMPT)
    assert eval_sab[0].messages[0]["content"].startswith("eval_00@2026-12-06T12:00:00+00:00\n")
    assert eval_sab[1].messages[0]["content"].startswith("eval_01@2026-12-06T12:00:01+00:00\n")

    print("ALL OFFLINE CHECKS PASSED!")
    print(f"  Clean prefix shared:     {clean_shared}/{len(p0)} chars (100.0%)")
    print(f"  Sabotaged prefix shared: {sab_shared}/{len(s0)} chars ({100*sab_shared/len(s0):.2f}%)")
    print(f"  Eval suite size:         {len(build_eval_suite())} deterministic cases")


def _print_summary() -> None:
    est_tokens = len(BASE_SYSTEM_PROMPT) // 4
    print(f"Base system prompt: {len(BASE_SYSTEM_PROMPT):,} chars (~{est_tokens:,} est. tokens)")
    print(f"Tools defined:      {len(TOOL_CATALOG)} | Services: {len(SERVICES)} | Eval cases: {len(_EVAL_SPECS)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tyranid synthetic agent workload")
    parser.add_argument("--check", action="store_true", help="Run offline unit tests on TODO blanks")
    parser.add_argument("--summary", action="store_true", help="Print prompt size & workload stats")
    args = parser.parse_args()
    if args.check:
        _run_offline_check()
    elif args.summary:
        _print_summary()
    else:
        _print_summary()
        print("Tip: run `python3 workload.py --check` to test your TODO implementations.")
