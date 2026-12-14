# Tettix

**Outside-in LLM inference benchmarking, Go gateway scheduling, kernel-level tuning, and 3D trace replay under bursty multi-turn agent workloads on a single constrained GPU.**

> **Hardware & Stack:** 1× NVIDIA Tesla T4 (`15 GB` VRAM, Turing `sm_75`, strict **`9.4 GB`** weights + KV budget) · `Qwen/Qwen2.5-3B-Instruct` (`float16` & INT4 AWQ) · **SGLang `1.0.0`** vs **vLLM `0.35.0`** · Zero-dependency **Go** Layer-1 proxy (`net/http`) · Strict OpenAI `json_schema` (`xgrammar` / `llguidance`) · Pure-deterministic Two-Axis evals · Single-file Three.js (`InstancedMesh`) + Web Audio 3D replay.
>
> *(Ancient Greek τέττιξ = cicada. Formerly named **Tyranid**; raw logs and PNG charts under [`results/`](results/) preserve original run prefixes unaltered.)*

---

## Why Tettix Exists

Most LLM serving benchmarks run single-turn synthetic prompts on unconstrained GPUs and report only latency or JSON-parse rate. Multi-turn AI agents fail in three very different ways in production:

1. **Session head-of-line blocking:** Under bursty concurrency, FIFO queues stall returning agent turns behind newly arriving sessions, inflating end-to-end **Session Job Completion Time (JCT)** while holding warm KV cache idle.
2. **Silent kernel/runtime cliffs:** Default serving flags can silently miss CUDA graphs or fall back to slow attention/quantization kernels on specific GPU architectures (`sm_75` vs `sm_80+`), leaving 25–50% of throughput on the table without raising a single error.
3. **Silent semantic degradation ("Hollow Rescue"):** Optimizations that look great on latency and schema-validity dashboards—such as 4-bit quantization on small models or compact constrained JSON—can still produce **100%-valid JSON with wrong tool calls or fabricated arguments**.

Tettix measures and optimizes an identical **64-agent × 3-turn (192-request)** SRE tool-calling workload outside-in—from the **Layer-1 Go gateway** down to **Layer-2 engine execution flags**—gating every single lever against a zero-LLM-judge deterministic Two-Axis evaluator.

---

## Headline Results (No Fake Hype)

Every number below is the **2-run interleaved mean** on a single Colab Pro Tesla T4 (`9.4 GB` VRAM cap, `xgrammar`, strict `json_schema`, `0` errors), auditable directly from [`results/`](results/).

### 1. Real Non-Sabotage Systems Wins (Controlled A/B on Identical Traffic)

These gains do **not** rely on undoing prompt sabotage—each row compares two runs over the **exact same canonicalized traffic** (or compares the final stack against an **already-clean, un-sabotaged** default server):

| Optimization Lever (Single-Knob A/B) | Engine | Baseline → Tuned | Key Measured Win | Measured Tradeoff / Quality Check |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1: Go Continuum Session Scheduler**<br>(`GATE64`: `conc=64`, `max_inflight=16`, `aging=3.0/s`, `TTL=30s`) | **SGLang `1.0.0`** | `s1b_gate16_fifo` → `s1b_gate16_continuum` | **Mean JCT `78.27s → 59.77s` (−23.6%)**<br>**Turn-2 TTFT p50 `20.75s → 517ms` (40×)**<br>Overall TTFT p50 `20.64s → 5.68s` (3.6×) | Wall flat (`90.1s → 92.2s`), JCT p95 flat (`89.7s → 91.6s`);<br>**TTFT p99 `27.7s → 61.2s`** (late Turn-0 admission wait) |
| **Layer 1: Go Continuum Session Scheduler**<br>(Same zero-dep Go proxy in front of vLLM) | **vLLM `0.35.0`** | `s1b_gate16_fifo` → `s1b_gate16_continuum` | **Mean JCT `123.04s → 97.19s` (−21.0%)**<br>**Turn-2 TTFT p50 `35.14s → 1.25s` (28×)**<br>Overall TTFT p50 `33.98s → 15.52s` (2.2×) | Wall flat (`142.0s → 145.1s`), JCT p95 flat (`141.5s → 142.4s`);<br>**TTFT p99 `40.1s → 83.8s`** (late Turn-0 admission wait) |
| **Layer 2: SGLang Decode CUDA Graph Cap**<br>(`--cuda-graph-max-bs-decode 32`, found via `server_sglang.log`) | **SGLang `1.0.0`** | `s1b_gate16_continuum` → `s2b2_cg32_continuum` | **Decode graph hit `8.1% → 100.0%`**<br>**Wall `92.2s → 68.5s` (−25.7%)**<br>**Mean JCT `59.77s → 43.23s` (−27.7%)**<br>**TPOT p50 `60.78ms → 45.35ms` (−25.4%)**<br>Out tok/s `234.8 → 316.4` (+34.8%)<br>`$/1M tok` `$0.0141 → $0.0105` (−25.5%) | Cost: **`+0.52s` boot**, **`+70 MB` VRAM**.<br>Output length flat (`112.8 → 112.9 tok`, pure compute).<br>**Eval (`max_tokens=256`): `100% Struct / 90% Sem` (`0.0%` drift)** |
| **Combined Stack vs. Already-Clean Default SGLang**<br>(Zero sabotage assumed on baseline) | **SGLang `1.0.0`** | `s0b_xgrammar_clean` → `s2b2_cg32_continuum` | **Mean JCT `72.78s → 43.23s` (−40.6%)**<br>**Wall `84.2s → 68.5s` (−18.6%)**<br>**TPOT p50 `60.11ms → 45.35ms` (−24.6%)**<br>`$/1M tok` `$0.0128 → $0.0105` (−18.0%) | Beats clean un-sabotaged default SGLang across wall time, JCT, decode latency, and cost—even with canonicalized traffic |

### 2. Gateway Prefix-Cache Defense (Honest Framing)

Production agent frameworks routinely inject dynamic timestamps, `request_id` headers, or unsorted tool definitions at the start of system prompts—silently busting Radix/Prefix KV caches (`95%+ → 0%` hit rate). Tettix's `--sabotage` switch reproduces this failure mode so the Go **Prompt Canonicalizer** can be verified as a **drop-in gateway defense**—**not** as an artificial speedup over already-clean prompts:

- **SGLang (`s0b_xgrammar_sab` → `s1_canon_only`, both `conc=16`):** Token hit rate **`0.2% → 95.4%`**, Peak KV **`62.0% → 11.0%`**, Wall **`281.0s → 86.5s`** (recovering the clean `84.2s` baseline; `$/1M tok` `$0.0432 → $0.0132`).
- **vLLM (`s0b_xgrammar_sab` → `s1_canon_only`, both `conc=16`):** Token hit rate **`0.0% → 95.8%`**, Peak KV **`62.1% → 11.4%`**, Wall **`691.1s → 146.1s`** (recovering the clean `155.3s` baseline; `$/1M tok` `$0.1061 → $0.0224`).
- **Full end-to-end recovery + non-sabotage stack (`trace_before` → `trace_after`):**
  - **SGLang:** `281.0s → 68.5s` (**4.10×** 2-run avg; frozen trace `281.57s → 68.15s`), Mean JCT `248.7s → 43.23s`, Peak KV `62.0% → 10.0%`, `$0.0432 → $0.0105 / 1M tok`.
  - **vLLM:** `691.1s → 145.1s` (**4.76×** 2-run avg; frozen trace `690.75s → 145.66s`), Mean JCT `613.9s → 97.19s`, Peak KV `62.1% → 10.3%`, `$0.1061 → $0.0222 / 1M tok`.

### 3. Two Optimizations Rejected by Deterministic "Hollow Rescue" Evals

- **INT4 AWQ (`Qwen2.5-3B-Instruct-AWQ`):** Cut weights `~6.2 GB → ~1.95 GB`, doubled KV capacity (`87,552 → 182,096` tokens), and delivered real speedups on vLLM's Turing `MarlinLinearKernel` (`+17.1%` Out tok/s; `1.74×` low-batch eval TPOT)—but doubled **Hollow Rescue** on 3B (`10% → 20%` vLLM / `25%` SGLang at `100%` valid JSON) and regressed SGLang TPOT `+53.8%` due to missing `sm_75` AWQMarlin support. **Rejected for this 3B T4 config; FP16 retained.**
- **Compact Constrained JSON (`disable_any_whitespace=True`):** Cut load wall time `−13.0%` (SGLang) / `−6.0%` (vLLM), but exposed a hidden vLLM-vs-SGLang whitespace divergence that triggered infinite numeric zero-loops on SGLang (`90% → 70% Sem`) and catastrophic token-distribution collapse on vLLM (**`95% Struct / 35% Sem / 60% Hollow Rescue`**). **Rejected.**

---

## System Architecture & Experimental Methodology

```mermaid
flowchart LR
    B["bench.py<br/>64 Agents x 3 Turns (192 Reqs)<br/>+ 20-Case Two-Axis Eval"] --> P1["Go Proxy: canonicalize.go<br/>Hoist Volatile Prefix +<br/>Stable-Sort tools[]"]
    P1 --> P2["Go Proxy: scheduler.go<br/>Continuum Priority + TTL<br/>Bounded Gate + HTTP 429"]
    P2 -->|"SSE FlushInterval=-1"| E["Layer-2 Engine (1x T4, 9.4 GB Cap)<br/>SGLang 1.0.0 (cg32) / vLLM 0.35.0<br/>xgrammar / llguidance"]
    E -->|"JSONL + 0.5s /metrics"| S["scoreboard.py<br/>Scoreboards + Charts"]
    E -->|"Frozen Traces"| R["replay.html<br/>3D Three.js + Web Audio Sim"]
```

### Locked Experimental Invariants

- **Strict VRAM Parity (`9.4 GB` weights + KV budget, `max_model_len = 8192`):** Both engines are explicitly capped to identical KV-token budgets—**`87,552` KV tokens** for FP16 (`5,472` blocks of 16 in vLLM) and **`182,096` KV tokens** for INT4 AWQ (`11,381` blocks in vLLM)—mirroring a realistic 7B/L4 memory squeeze on a single T4 (`15,360 MiB`).
- **Realistic Multi-Turn SRE Agent Workload (`workload.py`):**
  - **Load mode:** `64` concurrent sessions × `3` turns = `192` requests (`max_tokens=128`), sharing a `~2,500`-token SRE system prompt + 10-tool catalog + 10 service runbooks (growing to `3,071–3,306` tokens by Turn 2), constrained to strict OpenAI `json_schema` (`TOOL_CALL_SCHEMA`).
  - **Eval mode (Zero LLM-as-a-Judge):** `20` deterministic SRE incident scenarios (`conc=4`, upgraded from `max_tokens=160` in Stage 0b–1b to `max_tokens=256` in Stage 2 to eliminate length-truncation confounds), graded on two orthogonal axes (`arXiv:2609.23742`):
    - **Axis 1 (`Struct%`):** Valid JSON conforming strictly to `TOOL_CALL_SCHEMA`.
    - **Axis 2 (`Sem%`):** Exact deterministic match on tool choice, service, region, unit-converted `window_minutes` (e.g., `2h → 120`), numeric/`null` `threshold`, and `requires_approval` safety rules.
    - **Hollow Rescue (`Hollow% = Struct% − Sem%`):** Responses that pass schema validation while silently emitting wrong tools or broken arguments.
- **Cost Metric (`scoreboard.py`):** `$/1M total tokens` (prompt + completion) computed from actual wall time at a `$0.35/hr` cloud T4 rate: `(wall_s / 3600) * 0.35 / (total_tokens / 1e6)`.
- **Same-Workload Waterfall Invariant:** Every run from Stage 0 through Stage 2 executes the exact same 64×3 workload so `trace_before.jsonl → Stage 1 → Stage 2 → trace_after.jsonl` remains strictly apples-to-apples.

---

## Outside-In Engineering Deep Dive

*(The interactive 3D replay in `replay.html` intentionally simplifies away engine names, vLLM comparisons, grammar backends, and rejected levers for accessibility. Everything omitted there is documented in full below.)*

### Stage 0: Constrained Decoding Tax, Grammar Backends & Prefix Thrashing

Before touching proxies or kernels, Stage 0 measured unconstrained decoding (`Stage 0a`) against strict `json_schema` decoding with both **`xgrammar`** and **`llguidance`** (`Stage 0b`), under clean vs. cache-busted (`--sabotage`) prefixes (`conc=16`).

| Stage / Run (`conc=16`) | Engine | Grammar | Sab | Wall (s) | TTFT p50 | TTFT p99 | TPOT p50 | TokHit% | PeakKV% | $/1M tok | Eval Struct / Sem / Hollow |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `s0a` Unconstrained Clean | SGLang | `none` | no | 68.2 | 196ms | 3.41s | 62.7ms | 95.6% | 12.0% | $0.0105 | `0% / 0% / 0%` (strict eval) |
| `s0b` Clean (`xgrammar`) | SGLang | `xgrammar` | no | 84.2 | 275ms | **3.29s** | 60.1ms | 95.6% | 12.0% | $0.0128 | `80% / 80% / 0%` *(cap=160)* |
| `s0b` Clean (`llguidance`) | SGLang | `llguidance` | no | 86.2 | 257ms | 3.56s | 63.1ms | 95.6% | 12.0% | $0.0131 | `80% / 80% / 0%` *(eval p99 6.10s)* |
| `s0b` Sabotaged (`trace_before`) | SGLang | `xgrammar` | yes | **281.0** | 1.57s | 14.48s | 199.2ms | **0.2%** | **62.0%** | $0.0432 | — |
| `s0a` Unconstrained Clean | vLLM | `none` | no | 130.4 | 546ms | 5.13s | 115.3ms | 95.4% | 12.2% | $0.0200 | `0% / 0% / 0%` (strict eval) |
| `s0b` Clean (`xgrammar`) | vLLM | `xgrammar` | no | 155.3 | 977ms | **6.33s** | 110.1ms | 95.4% | 12.2% | $0.0236 | `80% / 75% / 5%` *(cap=160)* |
| `s0b` Clean (`llguidance`) | vLLM | `llguidance` | no | 155.0 | 1.00s | 7.30s | 111.5ms | 95.4% | 12.2% | $0.0235 | `80% / 75% / 5%` *(eval p99 5.01s)* |
| `s0b` Sabotaged (`trace_before_vllm`) | vLLM | `xgrammar` | yes | **691.1** | 7.25s | 44.86s | 456.7ms | **0.0%** | **62.1%** | $0.1061 | — |

**Key Stage 0 findings:**
- **Strict JSON is mandatory, and `xgrammar` wins tail latency:** Unconstrained decoding passed `0/20` strict-schema eval cases (and only `57–64%` loose JSON on load). Enforcing `json_schema` added a modest ~19–23% clean wall-time tax (`68.2s → 84.2s` SGLang; `130.4s → 155.3s` vLLM). Across every load and eval pair, **`xgrammar` beat `llguidance` on TTFT p99** (most sharply on SGLang eval: `2.13s` vs `6.10s`) and was locked for Stages 1–2.
- **Prefix cache invalidation multiplies both compute and VRAM:** A single dynamic line at byte 0 dropped cache hit rates from `95.5% → 0%`, forcing full 3K-token recomputation on every turn, spiking Peak KV from **`12% → 62%`**, and inflating wall time `3.3×` on SGLang (`84.2s → 281.0s`) and `4.4×` on vLLM (`155.3s → 691.1s`).
- **Real eval-truncation audit:** In Stage 0b, all `4/20` structural failures under strict JSON were valid pretty-printed outputs clipped right at `max_tokens=160` (plus 1 genuine vLLM Hollow Rescue on `eval_06`, misconverting `1.5h → 180m`). Stage 2 raised the eval cap to `max_tokens=256`, establishing a clean untruncated FP16 ceiling of **`100% Struct / 90% Sem / 10% Hollow`** on both engines.

![Stage 0b KV-Cache Pressure: Clean vs Prefix-Sabotaged](results/2026-12-12_T4_stage0b_vram9.4g/kv_timeline.png)
*Stage 0b KV-cache timeline: clean prompts stay flat at ~12% KV (`84–155s`), while busted prefixes thrash to 62% KV across `281s` (SGLang) and `691s` (vLLM).*

![Stage 0b TTFT Waterfall: xgrammar vs llguidance](results/2026-12-12_T4_stage0b_vram9.4g/latency_waterfall.png)
*Stage 0b TTFT p50 vs p99 across both engines and grammar backends (`xgrammar` consistently edges out `llguidance` on tail latency).*

---

### Stage 1: Zero-Dependency Go Layer-1 Proxy (`proxy/`)

Rather than modifying model serving internals first, Stage 1 places a lean, **stdlib-only Go reverse proxy** (`FlushInterval: -1` for unbuffered SSE streaming, `4 MiB` hard body cap, bounded `1,024`-entry session map, graceful shutdown, `10` `-race` tests) directly in front of vLLM or SGLang:

1. **Prompt Canonicalizer (`proxy/canonicalize.go`):** Detects leading volatile lines (`timestamp`, `request_id`, `s00_t00@ISO8601`) in `messages[0]`, hoists them to the end of the last `user` message as `\n[hoisted: ...]`, and stably sorts `tools[]` alphabetically via `sort.SliceStable`—preserving semantics while restoring byte-identical prefixes.
2. **Continuum-Style Session Scheduler (`proxy/scheduler.go`, inspired by [`arXiv:2511.02230`](https://arxiv.org/abs/2511.02230)):** Enforces a bounded admission gate (`--max-inflight`, `--max-queue`, failing fast with `HTTP 429` + `Retry-After` when full) and scores queued requests to finish active warm sessions ahead of brand-new Turn-0 arrivals:

```text
priority = turnIdx * 100.0 + (isWarmWithinTTL ? 50.0 : 0.0) + waitedSeconds * agingPerSec
```

#### Experimental Hygiene: Stage 1a Confounds Caught & Fixed in Stage 1b

Our first exploratory Stage 1a run (`results/2026-12-12_T4_stage1_vram9.4g/`) proved the Canonicalizer (`s1_canon_only`), but an honest audit caught **four experimental confounds** in its `full_proxy` / `burst32` Continuum runs:
- Changed `max_inflight` (`12`) and `priority` simultaneously instead of holding concurrency fixed.
- Left the client semaphore at `conc=16`, starving the proxy queue of visibility into waiting turns.
- Set `aging=25.0/s`, which let waiting Turn-0 requests overtake Turn-1 after only 6 seconds.
- Accidentally ran `s1_eval_proxy` on *clean* prompts (`rewritten=0/20`).

**Stage 1b (`results/2026-12-13_T4_stage1b_vram9.4g/`) fixed all four confounds:** client concurrency was opened to `64` (`GATE64`) so the proxy became the sole `max_inflight=16` gate, `aging` was tuned to `3.0/s`, FIFO vs. Continuum ran as 2 interleaved A/B pairs over identical canonicalized traffic, and `s1b_eval_proxy_sab` verified `rewritten=20/20` (confirming hoisted metadata added `+10–25` reasoning tokens—another reason Stage 2 moved evals to `max_tokens=256`).

| Controlled Stage 1b Run (`GATE64`, `max_inflight=16`) | Engine | Wall (s) | Mean JCT | JCT p95 | TTFT p50 | Turn-2 TTFT p50 | TTFT p99 | TPOT p50 | PeakKV% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s1b_gate16_fifo` | SGLang | 90.05 | 78.27s | 89.71s | 20.64s | 20.75s | **27.72s** | 59.24ms | 11.0% |
| `s1b_gate16_continuum` | SGLang | 92.20 | **59.77s (−23.6%)** | 91.63s | **5.68s (3.6×)** | **517ms (40×)** | 61.22s | 60.78ms | **10.0%** |
| `s1b_gate16_fifo` | vLLM | 142.00 | 123.04s | 141.48s | 33.98s | 35.14s | **40.05s** | 92.82ms | 11.5% |
| `s1b_gate16_continuum` | vLLM | 145.05 | **97.19s (−21.0%)** | 142.37s | **15.52s (2.2×)** | **1.25s (28×)** | 83.80s | 92.84ms | **10.3%** |

**Why this matters:** Without changing GPU throughput by a single FLOP, prioritizing returning sessions clears active agents **18.5s–25.9s faster on average** while keeping `JCT p95` flat—transparently trading higher initial wait on late Turn-0 arrivals (`TTFT p99`) for dramatically snappier multi-turn completion and lower concurrent KV footprint.

![Stage 1b Continuum vs FIFO TTFT Tradeoff](results/2026-12-13_T4_stage1b_vram9.4g/latency_waterfall.png)
*Controlled Stage 1b A/B: Continuum slashes median TTFT by 3.6× (SGLang) and 2.2× (vLLM) while honestly surfacing the deferred Turn-0 p99 wait.*

![Stage 1b KV-Cache Timeline Under Go Proxy](results/2026-12-13_T4_stage1b_vram9.4g/kv_timeline.png)
*Under the Go proxy, KV-cache pressure stays pinned at 10.0–11.5% across both engines (down from 62% pre-canonicalization).*

---

### Stage 2 (Champion): Log-Driven SGLang Decode CUDA Graph Cap & Amdahl's Law Stop

Auditing `server_sglang.log` from Stage 1b revealed an unexpected execution cliff: under the `9.4 GB` VRAM cap, **SGLang `1.0.0` defaulted to capturing decode CUDA graphs only up to `bs = [1, 2, 4, 8]`**. Because the proxy feeds steady-state `bs = 16` batches, **91.9% (`34/37`) of decode steps fell back to eager Python/CPU kernel launches** (by contrast, vLLM `0.35.0` already captured decode CUDA graphs up to `bs = 256`).

Adding a single server flag—`--cuda-graph-max-bs-decode 32`—captured `bs = [1, 2, 4, 8, 12, 16, 24, 32]` at a trivial cost of **`+0.52s` startup (`2.37s → 2.89s`)** and **`+70 MB` VRAM (`0.11 GB` total, leaving `4.27 GB` free)**, flipping decode CUDA-graph hit rate from **`8.1% → 100.0%`** (`36/36` and `37/37` across repeats):

| SGLang FP16 + Go Proxy (`GATE64`) | Decode CG Hit | Avg Out Tok | Wall (s) | Mean JCT | JCT p95 | TTFT p50 | TPOT p50 | Out tok/s | $/1M tok | Eval (256 cap) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Stage 1b (`default bs ≤ 8`) | 8.1% | 112.8 | 92.2 | 59.77s | 91.63s | 5.68s | 60.78ms | 234.8 | $0.0141 | `100% / 90% / 10%` |
| **Stage 2b L2 (`--cuda-graph-max-bs-decode 32`)** | **100.0%** | **112.9** *(+0.1%)* | **68.5** *(−25.7%)* | **43.23s** *(−27.7%)* | **67.49s** *(−26.3%)* | **2.97s** *(−47.6%)* | **45.35ms** *(−25.4%)* | **316.4** *(+34.8%)* | **$0.0105** *(−25.5%)* | **`100% / 90% / 10%`** *(0.0% drift)* |

Repeat-to-repeat variance was `<1.1%` (`68.15s` vs `68.87s`). Notice `TTFT p50` dropped **−47.6%** (`5.68s → 2.97s`) purely via **Little's Law**: faster decode drains the 16 proxy slots 35% quicker, cutting queue wait for every waiting turn.

#### Amdahl's Law Stopping Proof (Why Stage 2 Stopped Here)

In `sglang_s2b2_cg32_continuum_1` (`68.15s` wall time), the server generated `21,692` completion tokens at steady-state CUDA-graphed decode throughput of `~340 tok/s`:

$$\frac{21{,}692\text{ tok}}{340\text{ tok/s}} \approx 63.8\text{ s} \implies \mathbf{93.6\%}\text{ of total wall time is pure CUDA-graphed FP16 decode.}$$

Only **`~4.4s` (`6.4%`)** remains across prefill, grammar masking, proxy hops, and scheduling combined. Tuning chunked prefill (`--enable-mixed-chunk`) or GPU→CPU KV offload (`HiCache` / `OffloadingConnector`, when Peak KV is only `10%`) has near-zero ceiling on this workload—so Stage 2 cleanly locked `s2b2_cg32_continuum` as the SGLang FP16 champion.

![Stage 2b cg32 Champion KV Timeline](results/2026-12-13_T4_stage2b_cg32_vram9.4g/kv_timeline.png)
*Final SGLang champion (`--cuda-graph-max-bs-decode 32`): 192 requests across 64 agents completed in `68.5s` avg (`68.15s` frozen trace) at ≤10% Peak KV.*

---

### Stage 2 (Rejected): Two Optimizations Caught by "Hollow Rescue" Evals

Before shipping `cg32`, we tested two popular inference levers on top of the Stage 1 Go proxy and ran every candidate through the untruncated (`max_tokens=256`, 20 sabotaged cases) deterministic Two-Axis evaluator. **Both looked appealing on naive throughput/schema metrics—and both failed the accuracy gate.**

| Stage 2 Candidate (`GATE64` + Go Proxy) | Engine | Load Wall (s) | Load TPOT p50 | Load Avg Tok | PeakKV% | Eval Struct% | Eval Sem% | **Hollow Rescue%** | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| FP16 Baseline (Stage 1b + 2a eval) | SGLang | 92.2 | 60.78ms | 112.8 | 10.0% | 100.0% | **90.0%** | **10.0%** | Reference |
| FP16 Baseline (Stage 1b + 2a eval) | vLLM | 145.1 | 92.84ms | 113.8 | 10.3% | 100.0% | **90.0%** | **10.0%** | Reference |
| **`cg32` Decode CUDA Graph Cap** | **SGLang** | **68.5** | **45.35ms** | **112.9** | **10.0%** | **100.0%** | **90.0%** | **10.0%** | **SHIPPED** |
| **INT4 AWQ** (`Qwen2.5-3B-Instruct-AWQ`) | vLLM (`Marlin`) | 115.8 *(−20.1%)* | 79.89ms *(−14.0%)* | 106.5 *(−6.5%)* | **4.85%** | 100.0% | 80.0% | **20.0%** *(+10pp)* | **Rejected (3B T4)** |
| **INT4 AWQ** (`Qwen2.5-3B-Instruct-AWQ`) | SGLang (`awq`) | 118.2 *(+28.2%)* | 93.47ms *(+53.8%)* | 95.5 *(−15.3%)* | **4.50%** | 100.0% | 75.0% | **25.0%** *(+15pp)* | **Rejected (3B T4)** |
| **Compact JSON** (`disable_any_whitespace`) | SGLang | 80.2 *(−13.0%)* | 64.03ms *(+5.3%)* | 92.0 *(−18.4%)* | 9.5% | 80.0% | 70.0% | 10.0% *(+4 zero-loops)* | **Rejected** |
| **Compact JSON** (`disable_any_whitespace`) | vLLM | 136.4 *(−6.0%)* | 108.91ms *(+17.3%)* | 95.0 *(−16.6%)* | 10.0% | 95.0% | **35.0%** | **60.0%** *(+50pp!)* | **Rejected** |

#### Rejected Lever 1: INT4 AWQ (`Stage 2a`) — Fair Accuracy-vs-VRAM & Turing Kernel Tradeoff

To be completely fair to **AWQ** and **Marlin**, quantization delivered major genuine benefits on vLLM:
- **2.08× KV-cache headroom:** Shrinking weights from `~6.2 GB → ~1.95 GB` expanded the `9.4 GB` KV pool from `87,552 → 182,096` tokens, halving Peak KV occupancy (`10.3% → 4.85%`).
- **Real Turing `MarlinLinearKernel` compute gains on vLLM `0.35.0`:** Separating out the `−6.5%` shorter-output confound (`21,853 → 20,441` tokens), vLLM's fused W4A16 Marlin kernel delivered **`+17.1%` higher `Out tok/s`** (`150.7 → 176.5`) and **`−14.0%` faster load TPOT** (`92.8ms → 79.9ms`)—and on low-batch bandwidth-bound evals (`conc=4`), **`1.74×` faster TPOT (`43.66ms → 25.11ms`)** and **`1.65×` faster wall time (`39.4s → 23.9s`)**.
- **Headline flip on T4 (`sm_75`):** SGLang `1.0.0`'s `AWQMarlin` requires `sm_80+` and fell back to unoptimized `quant=awq`, regressing TPOT **`+53.8%`** (`60.8ms → 93.5ms`). As a result, **vLLM AWQ beat SGLang AWQ on T4** (`115.8s` vs `118.2s` load; `25.1ms` vs `69.9ms` eval TPOT).

**Why we rejected AWQ specifically for Tettix's 3B T4 champion:** On a small 3B model, 4-bit quantization doubled Hollow Rescue (`10% → 20–25%`) at `100%` JSON validity—silently corrupting numeric tool arguments (e.g., `eval_04` emitted `threshold: null` instead of `6`; `eval_10` emitted `window_minutes: 90` even though its own `reasoning_steps` stated `"15-minute window"`). On larger `7B–70B+` models or VRAM-starved workloads where `10%` KV is not available, AWQ + Marlin is frequently the right production trade; here, FP16 already fits at `10%` KV with superior accuracy and faster SGLang execution.

![Stage 2a INT4 AWQ KV Timeline and Turing Marlin Crossover](results/2026-12-13_T4_stage2a_vram9.4g/kv_timeline.png)
*Stage 2a AWQ: Peak KV halves to 4.5–4.9% (182K KV capacity), and vLLM's Turing `MarlinLinearKernel` (`115.8s`) overtakes SGLang's non-Marlin `quant=awq` (`118.2s`).*

#### Rejected Lever 2: Compact Constrained JSON (`Stage 2b L1`) — Hidden Engine Divergence & Collapse

Disabling JSON whitespace (`--constrained-json-disable-any-whitespace` in SGLang; `disable_any_whitespace=True` in vLLM) cut output tokens by `16.6–18.4%` and shaved `6–13%` off load wall time—then failed catastrophically on the Two-Axis eval due to a **subtle engine implementation divergence**:
- **SGLang** kept single spaces after colons (`"tool_name": "..."`). It still picked **`20/20` correct tools**, but disallowing `\n` after numbers trapped `4/20` numeric `threshold` cases (`eval_06, 12, 14, 18`) in infinite trailing-zero/decimal loops (`25000000...`, `250.005999...`) straight to the `256`-token cap (`80% Struct / 70% Sem`).
- **vLLM** stripped *every* space (`"tool_name":"..."`). Removing that single space shifted tokenization at token #4 off `Qwen2.5-3B-Instruct`'s training distribution, collapsing `11/20` cases onto wrong tools (`fetch_logs` 8×, `scale_replicas` 5×—e.g., `eval_19` emitted `scale_replicas` while its own `reasoning_steps` reasoned for `check_deploy_diff`), producing **`95% Struct / 35% Sem / 60% Hollow Rescue`** plus 1 infinite zero-loop (`eval_18`).

---

## Hardware-Scoped Engine Audit: SGLang `1.0.0` vs vLLM `0.35.0` on Turing T4 (`sm_75`)

Inspecting the actual server startup logs (`results/*/server_*.log`) explains **both** why SGLang leads in FP16 and why vLLM overtakes SGLang in INT4 AWQ on a Tesla T4:

| Subsystem (Verified from Server Logs) | SGLang `1.0.0` on T4 (`sm_75`) | vLLM `0.35.0` on T4 (`sm_75`) | Hardware Scope Impact |
| :--- | :--- | :--- | :--- |
| **FP16 Attention Backend** | Native `flashinfer` | Falls back from FA2 (`sm_80+`) → `TRITON_ATTN` | Cross-engine FP16 gap (`1.7×–2.5×`) is **T4/Turing-scoped**; L4 (`sm_89`) / A100 (`sm_80`) unlocks FA2 on vLLM and narrows the gap |
| **Decode CUDA Graphs (FP16)** | Full graphs, but defaulted to `bs ≤ 8` under `9.4 GB` cap → **fixed with `--cuda-graph-max-bs-decode 32`** | Piecewise CUDA graphs captured up to `bs = 256` by default | Within-engine Stage 0→1→2 deltas hold across GPUs |
| **INT4 AWQ Linear Kernel** | Falls back to unoptimized `quant=awq` (`AWQMarlin` requires `sm_80+`) | Auto-selects fused Turing **`MarlinLinearKernel`** (144 layers) | **Flips the T4 leaderboard:** vLLM AWQ beats SGLang AWQ (`115.8s` vs `118.2s`; eval TPOT `25.1ms` vs `69.9ms`) |
| **Prefix Cache Engine** | `RustUnifiedTreeCore` RadixAttention | Block-level Automatic Prefix Caching (`block_size=16`) | Both achieve `95.4–95.8%` token hit rate once canonicalized |

---

## Why Prefix Eviction (`RR-Evict`) Was Split Into a Separate Repo

A real-data eviction audit of the Stage 2b champion trace (`sglang_s2b2_cg32_continuum_1.jsonl`) proved:
- **0 / 128 cold returning turns:** `min(cached_tokens) = 3,025` out of `3,071–3,306` prompt tokens across all Turn 1 and Turn 2 requests.
- Each agent generates only `~425` private tokens across 3 turns, so total KV footprint stays well below `50%` of the `87,552`-token pool (`10%` active peak KV); the `52.9s` TTFT p99 is purely proxy slot queueing behind 16 slots, **not** KV eviction.

Testing **RR-Evict** (`arXiv:2609.32278`) honestly requires a heavier long-context tool-output workload (`~2.5K` private tokens/agent + real tool-wait pauses) that actually triggers radix eviction. Mutating Tettix's workload mid-project would destroy the strict apples-to-apples `trace_before.jsonl → trace_after.jsonl` invariant—so **RR-Evict** (CPU eviction simulator, long-context T4 eviction stress test, and upstream SGLang OSS contributions) has been cleanly split into its own standalone repository.

---

## Interactive 3D Trace Visualization (`replay.html`)

[`replay.html`](replay.html) is a self-contained single-file (`140.8 KB`) **Three.js r170 (`InstancedMesh`) + procedural Web Audio API** browser simulation styled in a NieR:Automata YoRHa architectural palette—zero build step, zero runtime external data dependencies, driven 100% by **four real embedded T4 SGLang traces** (`s0`, `s1_fifo`, `s1_cont`, `s2_cg32`):

| Stage Tab in `replay.html` | Embedded Real T4 Trace | Visual Power-Up on the Bastion | Single-Trace Metrics Shown Live |
| :--- | :--- | :--- | :--- |
| **`0 · Raw Server`** | `sglang_s0b_xgrammar_sab_1` | Cracked unfortified core, 62% spiky red VRAM monoliths | Avg Finish `249.2s` · Run `281.6s` · `73 tok/s` · `0.2%` reuse |
| **`1 · + Memory Fix`** | `sglang_s1b_gate16_fifo_1` | Alignment Ring unfolds; VRAM drops to 11%; 64 agents queue in one ring | Avg Finish `80.9s` · Run `92.8s` · `233 tok/s` · `95.4%` reuse |
| **`2 · + Fast Lanes`** | `sglang_s1b_gate16_continuum_1` | 8 barrier pylons fence off outer Turn-0 ring; evolved Turn 1–2 golden darts fly the elevated inner express highway | Avg Finish `58.8s` · Run `91.5s` · `237 tok/s` · `95.4%` reuse |
| **`3 · + GPU Lock`** | `sglang_s2b2_cg32_continuum_1` | Lotus-open armor + crystalline Polygon Brain unlocks a clickable **60 FPS 3D CUDA Graph modal** contrasting `bs ≤ 8` eager fallback vs `bs=32` 100% lock | Avg Finish `43.4s` · Run `68.2s` · `318 tok/s` · `95.4%` reuse |

**Visual mechanics mapped 1:1 to real trace telemetry:**
- **64 living origami triangle agents** evolving visually across Turn 0 → Turn 1 → Turn 2 as they cycle through **16 explicit white dock platforms** mirrored by **16 live HUD slot pips**.
- **32 live 3D VRAM monolith pillars** tracking real 0.5s `/metrics` KV occupancy timelines.
- **Interactive 3D CUDA Graph modal** (unlocked on Stage 3 by clicking the core) illustrating why Stages 0–2 fell back to CPU step-by-step launches whenever 9–16 slots were active (`91.9%` of batches) and how Stage 3 locks all 16 slots into one wave.

> **Intentional Scope Boundary:** `replay.html` deliberately omits hardware/engine jargon (`SGLang`, `vLLM`, `T4 sm_75`), grammar backend tradeoffs (`xgrammar` vs `llguidance`), and rejected Stage 2 levers (`INT4 AWQ`, `Compact JSON`, `Hollow Rescue`) so any viewer can intuit the core systems mechanics cleanly in 60 seconds. All omitted comparisons, negative results, and kernel caveats live in full in this README and [`results/`](results/).
>
> **Viewing locally:** Open [`replay.html`](replay.html) directly in any modern browser (a hosted site link will be added once deployed).

---

## Repository Layout & Frozen Artifacts

| Path | Responsibility |
| :--- | :--- |
| [`proxy/`](proxy/) | Zero-dep Go Layer-1 gateway (`canonicalize.go`, `scheduler.go`, `main.go` + 10 `-race` tests). |
| [`workload.py`](workload.py) | Deterministic 64×3 multi-turn SRE agent generator, `--sabotage` switch, `TOOL_CALL_SCHEMA`, 20-case Two-Axis grader. |
| [`bench.py`](bench.py) | Async OpenAI SSE benchmark client (`httpx`), TTFT/TPOT/JCT stats, `/metrics` 0.5s poller, Two-Axis grading. |
| [`mock_server.py`](mock_server.py) | Zero-GPU stdlib fake OpenAI SSE + `/metrics` server for local testing and failure drills. |
| [`scoreboard.py`](scoreboard.py) | Aggregates run folders into `scoreboard.md`/`.csv`, `latency_waterfall.png`, and `kv_timeline.png`. |
| [`colab_runner.ipynb`](colab_runner.ipynb) | Reproducible Colab T4/L4 notebook covering `STAGE="0a" \| "0b" \| "1" \| "1b" \| "2a" \| "2b" \| "2b_cg32"`. |
| [`replay.html`](replay.html) | Self-contained 3D Three.js + Web Audio interactive trace simulation (4 embedded SGLang T4 traces). |
| [`results/`](results/) | All 7 raw T4 experiment folders (`.jsonl`, `_timeline.jsonl`, `_meta.json`, server/proxy logs, scoreboards, PNG charts). |

**Frozen apples-to-apples replay pairs:**
- **SGLang:** [`results/2026-12-12_T4_stage0b_vram9.4g/trace_before.jsonl`](results/2026-12-12_T4_stage0b_vram9.4g/trace_before.jsonl) (`281.57s` wall, `0.2%` hit, `62.0%` KV) → [`results/2026-12-13_T4_stage2b_cg32_vram9.4g/trace_after.jsonl`](results/2026-12-13_T4_stage2b_cg32_vram9.4g/trace_after.jsonl) (`68.15s` wall, `43.37s` Mean JCT, `95.4%` hit, `10.0%` KV).
- **vLLM:** [`results/2026-12-12_T4_stage0b_vram9.4g/trace_before_vllm.jsonl`](results/2026-12-12_T4_stage0b_vram9.4g/trace_before_vllm.jsonl) (`690.75s` wall, `0.0%` hit, `62.0%` KV) → [`results/2026-12-13_T4_stage1b_vram9.4g/trace_after_vllm.jsonl`](results/2026-12-13_T4_stage1b_vram9.4g/trace_after_vllm.jsonl) (`145.66s` wall, `97.14s` Mean JCT, `95.8%` hit, `10.2%` KV).

---

## Quick Local Verification (0 GPU)

Every core algorithm and scoring pipeline runs locally with zero GPU cost:

```bash
# 1. Run Go Layer-1 Proxy unit + concurrency race tests (10 tests, stdlib only)
cd proxy && go test -race -v ./... && cd ..

# 2. Run offline Python checks for workload, SSE client, and scoreboard math
python3 workload.py --check
python3 bench.py --check
python3 scoreboard.py --check

# 3. Regenerate any scoreboard & charts from committed T4 results
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scoreboard.py --dir results/2026-12-13_T4_stage1b_vram9.4g
```

**Local end-to-end smoke test (3 terminals — mock server + Go proxy + bench):**

```bash
# Terminal 1: local fake OpenAI SSE server
python3 mock_server.py --port 8000

# Terminal 2: Go Layer-1 Proxy with Canonicalizer + Continuum priority
cd proxy && go run . --listen :8080 --upstream http://127.0.0.1:8000 --max-inflight 4 --aging-per-sec 3.0

# Terminal 3: run sabotaged multi-turn traffic through the proxy
.venv/bin/python bench.py --url http://127.0.0.1:8080 --sessions 8 --turns 3 --concurrency 8 --sabotage --strict-json
```

To reproduce the full GPU runs on a Colab Pro T4 (or L4), open [`colab_runner.ipynb`](colab_runner.ipynb) and select `STAGE` (`"0a"`, `"0b"`, `"1"`, `"1b"`, `"2a"`, `"2b"`, or `"2b_cg32"`).

---

## References

- **Continuum (Multi-Turn Agent Session Scheduling):** [`arXiv:2511.02230`](https://arxiv.org/abs/2511.02230)
- **Two-Axis Constrained Decoding Evaluation ("Hollow Rescue"):** [`arXiv:2609.23742`](https://arxiv.org/abs/2609.23742)
- **RR-Evict (Request-Resumption KV Eviction — split to standalone repo):** [`arXiv:2609.32278`](https://arxiv.org/abs/2609.32278)
- **Inference Engines & Grammar Backends:** [SGLang](https://github.com/sgl-project/sglang) · [vLLM](https://github.com/vllm-project/vllm) · [xgrammar](https://github.com/mlc-ai/xgrammar) · [llguidance](https://github.com/guidance-ai/llguidance)
