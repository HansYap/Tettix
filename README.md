# Tettix

**Outside-in LLM inference optimization for bursty multi-turn AI agents on one constrained GPU: a Go gateway scheduler, engine-level tuning, deterministic accuracy gates, and a 3D replay of the real traces.**

<p align="center">
  <img src="docs/replay_stage0.png" width="49%" alt="replay.html, Stage 0: raw server with 0.2% cache reuse, red VRAM pressure, 249.2s average agent finish">
  <img src="docs/replay_stage3.png" width="49%" alt="replay.html, Stage 3: full stack with 93-95% cache reuse, 10% VRAM, 43.4s average agent finish">
</p>
<p align="center"><strong><a href="https://tettix.hans-yapweihan.workers.dev">▶ Live demo</a></strong></p>
<p align="center"><em><a href="replay.html"><code>replay.html</code></a> replaying real T4 traces. Left: the raw server (249.2s average agent finish). Right: the full optimized stack (43.4s).</em></p>

**Stack:** 1× NVIDIA Tesla T4 (15 GB, Turing `sm_75`, capped at a 9.4 GB weights + KV budget) · `Qwen/Qwen2.5-3B-Instruct` (FP16 and INT4 AWQ) · SGLang `1.0.0` vs vLLM `0.35.0` · stdlib-only Go proxy · strict OpenAI `json_schema` (`xgrammar` / `llguidance`) · deterministic Two-Axis evals · single-file Three.js + Web Audio replay.

---

## Why

Multi-turn agents fail in production in three ways that single-turn latency benchmarks don't catch:

1. **Session head-of-line blocking.** FIFO queues park returning agent turns behind brand-new sessions, so end-to-end session completion time (JCT) grows while warm KV cache sits idle.
2. **Silent kernel cliffs.** Default serving flags can quietly miss CUDA graphs or fall back to slow attention or quantization kernels on a given GPU architecture, costing 25–50% of throughput without raising an error.
3. **Hollow Rescue.** Optimizations that look good on latency and schema-validity dashboards, such as 4-bit quantization or compact JSON, can still produce 100%-valid JSON with the wrong tool or wrong arguments.

Tettix optimizes one fixed workload (64 agents × 3 turns = 192 SRE tool-calling requests) from the outside in: first a Go gateway, then engine flags. Every lever has to pass a deterministic accuracy gate before it ships.

---

## Results

All numbers are 2-run means on a Colab Pro T4 (9.4 GB cap, `xgrammar`, strict `json_schema`, 0 errors) and are auditable in [`results/`](results/).

### Shipped

| Lever (single-knob A/B) | Engine | Main win | Tradeoff / quality |
| :--- | :--- | :--- | :--- |
| **Go Continuum session scheduler** (16 GPU slots, aging 3.0/s, 30s TTL) | SGLang | Mean JCT **78.27s → 59.77s (−23.6%)**; Turn-2 TTFT p50 **20.75s → 517ms (40×)** | Wall and JCT p95 flat; TTFT p99 27.7s → 61.2s (late Turn-0 arrivals wait longer) |
| Same proxy in front of vLLM | vLLM | Mean JCT **123.04s → 97.19s (−21.0%)**; Turn-2 TTFT p50 **35.14s → 1.25s (28×)** | Wall and JCT p95 flat; TTFT p99 40.1s → 83.8s |
| **SGLang decode CUDA-graph cap** (`--cuda-graph-max-bs-decode 32`) | SGLang | Decode graph hits **8.1% → 100%**; wall **92.2s → 68.5s (−25.7%)**; mean JCT **59.77s → 43.23s (−27.7%)**; TPOT p50 **60.78 → 45.35ms** | +0.52s startup, +70 MB VRAM; eval unchanged (100% Struct / 90% Sem) |
| **Full stack vs an already-clean default SGLang** | SGLang | Mean JCT **72.78s → 43.23s (−40.6%)**; wall 84.2s → 68.5s (−18.6%); $/1M tok $0.0128 → $0.0105 | No prompt sabotage assumed on the baseline |

### Prefix-cache defense

Agent frameworks often put timestamps or request IDs at the top of the system prompt, which drops prefix-cache hits from 95% to 0%. The `--sabotage` switch reproduces this, and the Go canonicalizer undoes it. That makes the canonicalizer a gateway defense, not a speedup over prompts that were already clean:

- **SGLang:** cache hits 0.2% → 95.4%, peak KV 62.0% → 11.0%, wall 281.0s → 86.5s (clean baseline: 84.2s).
- **vLLM:** cache hits 0.0% → 95.8%, peak KV 62.1% → 11.4%, wall 691.1s → 146.1s (clean baseline: 155.3s).
- **End to end (`trace_before` → `trace_after`):** SGLang 281.0s → 68.5s (**4.10×**), vLLM 691.1s → 145.1s (**4.76×**).

### Rejected by the accuracy gate

- **INT4 AWQ:** 2.08× KV headroom and real Marlin speedups on vLLM, but Hollow Rescue doubled (10% → 20% on vLLM, 25% on SGLang), and SGLang TPOT got 53.8% *slower* on T4.
- **Compact constrained JSON:** 6–13% faster load, but vLLM collapsed to **35% Sem / 60% Hollow Rescue** and SGLang fell into infinite number loops.

---

## Method

```mermaid
flowchart LR
    B["bench.py<br/>64 agents x 3 turns<br/>+ 20-case eval"] --> P1["canonicalize.go<br/>hoist volatile prefix,<br/>sort tools[]"]
    P1 --> P2["scheduler.go<br/>Continuum priority + TTL,<br/>bounded gate + 429"]
    P2 -->|"unbuffered SSE"| E["SGLang / vLLM<br/>1x T4, 9.4 GB cap"]
    E -->|"JSONL + 0.5s /metrics"| S["scoreboard.py<br/>tables + charts"]
    E -->|"frozen traces"| R["replay.html"]
```

- **Equal VRAM on both engines:** a 9.4 GB weights + KV budget (`max_model_len=8192`) gives 87,552 KV tokens for FP16 and 182,096 for INT4 AWQ.
- **Workload ([`workload.py`](workload.py)):** 64 sessions × 3 turns, `max_tokens=128`, sharing a ~2,500-token SRE system prompt with a 10-tool catalog and 10 service runbooks (3,071–3,306 tokens by Turn 2), constrained to a strict JSON schema. Every stage runs this exact workload, so `trace_before` → `trace_after` is apples-to-apples.
- **Two-Axis eval, no LLM judge:** 20 deterministic incident cases (`conc=4`; `max_tokens=160` in Stages 0–1, raised to 256 in Stage 2 to remove truncation).
  - **Struct%:** the output is valid JSON that matches the schema.
  - **Sem%:** exact match on tool, service, region, unit-converted window, threshold, and approval flag.
  - **Hollow Rescue = Struct% − Sem%:** valid JSON that is wrong.
- **Cost:** `$/1M tokens = (wall_s / 3600) × $0.35/hr ÷ (total_tokens / 1e6)`.

---

## Stage 0: Grammar tax and prefix thrashing

| Run (`conc=16`) | Engine | Grammar | Sab | Wall (s) | TTFT p50 | TTFT p99 | TPOT p50 | Cache hit | Peak KV | $/1M tok | Eval Struct / Sem / Hollow |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Unconstrained | SGLang | none | no | 68.2 | 196ms | 3.41s | 62.7ms | 95.6% | 12.0% | $0.0105 | 0 / 0 / 0% |
| Strict JSON | SGLang | `xgrammar` | no | 84.2 | 275ms | **3.29s** | 60.1ms | 95.6% | 12.0% | $0.0128 | 80 / 80 / 0% |
| Strict JSON | SGLang | `llguidance` | no | 86.2 | 257ms | 3.56s | 63.1ms | 95.6% | 12.0% | $0.0131 | 80 / 80 / 0% |
| **`trace_before`** | SGLang | `xgrammar` | yes | **281.0** | 1.57s | 14.48s | 199.2ms | **0.2%** | **62.0%** | $0.0432 | — |
| Unconstrained | vLLM | none | no | 130.4 | 546ms | 5.13s | 115.3ms | 95.4% | 12.2% | $0.0200 | 0 / 0 / 0% |
| Strict JSON | vLLM | `xgrammar` | no | 155.3 | 977ms | **6.33s** | 110.1ms | 95.4% | 12.2% | $0.0236 | 80 / 75 / 5% |
| Strict JSON | vLLM | `llguidance` | no | 155.0 | 1.00s | 7.30s | 111.5ms | 95.4% | 12.2% | $0.0235 | 80 / 75 / 5% |
| **`trace_before_vllm`** | vLLM | `xgrammar` | yes | **691.1** | 7.25s | 44.86s | 456.7ms | **0.0%** | **62.1%** | $0.1061 | — |

- **Strict JSON is required.** Unconstrained output passed 0/20 eval cases. The grammar costs 19–23% wall time, and `xgrammar` beat `llguidance` on TTFT p99 in every pair (SGLang eval: 2.13s vs 6.10s), so it was locked in for later stages.
- **One dynamic line at byte 0 wrecks everything.** Cache hits fall from 95% to 0%, peak KV jumps from 12% to 62%, and wall time grows 3.3× (SGLang) and 4.4× (vLLM).
- **The early eval failures were truncation.** All 4/20 Stage 0 structural failures were valid pretty-printed JSON cut off at 160 tokens. At 256 tokens, both engines reach 100% Struct / 90% Sem / 10% Hollow on FP16.

![Stage 0b KV-cache pressure: clean vs prefix-sabotaged](results/2026-12-12_T4_stage0b_vram9.4g/kv_timeline.png)
*Clean prompts hold about 12% KV; broken prefixes thrash to 62% for 281s (SGLang) and 691s (vLLM).*

---

## Stage 1: Go gateway ([`proxy/`](proxy/))

A stdlib-only Go reverse proxy sits in front of either engine. It streams SSE unbuffered (`FlushInterval: -1`), caps request bodies at 4 MiB, keeps a bounded session map, shuts down gracefully, and has 10 `-race` tests.

1. **Prompt canonicalizer ([`canonicalize.go`](proxy/canonicalize.go)):** moves a leading volatile line (timestamp, `request_id`) from the system prompt to the end of the last user message and stable-sorts `tools[]`, so prefixes are byte-identical again.
2. **Continuum-style scheduler ([`scheduler.go`](proxy/scheduler.go), after [arXiv:2511.02230](https://arxiv.org/abs/2511.02230)):** a bounded admission gate (HTTP 429 + `Retry-After` when full) that gives freed GPU slots to returning sessions first:

```text
priority = turnIdx × 100 + (seen within TTL ? 50 : 0) + secondsWaited × agingPerSec
```

At `aging=3.0/s`, a warm Turn-1 request (150 points) stays ahead of a new Turn-0 request for 50s, and no request can starve.

**Fixing the first attempt.** The exploratory Stage 1a runs had four confounds:
- `max_inflight` and priority were changed together.
- The client capped itself at `conc=16`, hiding waiting turns from the proxy.
- `aging=25/s` let Turn-0 requests overtake Turn-1 after 6s.
- The eval ran on clean prompts (`rewritten=0/20`).

Stage 1b fixed all four. The client opens 64 connections so the proxy is the only gate (16 slots), aging is 3.0/s, and FIFO vs Continuum run as interleaved pairs on identical traffic. The eval now runs on sabotaged prompts (`rewritten=20/20`).

| Stage 1b run (16 slots) | Engine | Wall (s) | Mean JCT | JCT p95 | TTFT p50 | Turn-2 TTFT p50 | TTFT p99 | TPOT p50 | Peak KV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO | SGLang | 90.05 | 78.27s | 89.71s | 20.64s | 20.75s | **27.72s** | 59.24ms | 11.0% |
| Continuum | SGLang | 92.20 | **59.77s** | 91.63s | **5.68s** | **517ms** | 61.22s | 60.78ms | **10.0%** |
| FIFO | vLLM | 142.00 | 123.04s | 141.48s | 33.98s | 35.14s | **40.05s** | 92.82ms | 11.5% |
| Continuum | vLLM | 145.05 | **97.19s** | 142.37s | **15.52s** | **1.25s** | 83.80s | 92.84ms | **10.3%** |

GPU throughput is unchanged, yet agents finish 18.5–25.9s sooner on average. The cost is a longer first wait for late-arriving Turn-0 requests, which shows up in TTFT p99.

![Stage 1b Continuum vs FIFO TTFT](results/2026-12-13_T4_stage1b_vram9.4g/latency_waterfall.png)
*The project was previously named Tyranid and renamed to Tettix; charts and logs generated before the rename, like this one, still show the old name.*

---

## Stage 2: SGLang decode CUDA-graph cap (shipped)

`server_sglang.log` showed that under the 9.4 GB cap, SGLang captured decode CUDA graphs only for batch sizes 1, 2, 4 and 8. With the proxy feeding batches of about 16, **91.9% of decode steps (34/37) fell back to eager kernel launches**. vLLM already captures up to batch size 256.

`--cuda-graph-max-bs-decode 32` captures `[1, 2, 4, 8, 12, 16, 24, 32]` for +0.52s startup and +70 MB VRAM (4.27 GB still free):

| SGLang FP16 + proxy | Decode graph hits | Avg out tok | Wall (s) | Mean JCT | JCT p95 | TTFT p50 | TPOT p50 | Out tok/s | $/1M tok | Eval (256 cap) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Default (graphs up to bs 8) | 8.1% | 112.8 | 92.2 | 59.77s | 91.63s | 5.68s | 60.78ms | 234.8 | $0.0141 | 100 / 90 / 10% |
| **`cg32`** | **100%** | 112.9 | **68.5** | **43.23s** | **67.49s** | **2.97s** | **45.35ms** | **316.4** | **$0.0105** | 100 / 90 / 10% |

Output length is flat, so the gain is pure compute, and the two runs differed by under 1.1%. TTFT p50 also halves even though prefill didn't change: by Little's Law, faster decode empties the 16 proxy slots sooner, so everyone queues less.

**Why stop here (Amdahl's Law).** In the frozen champion run (68.15s), 21,692 output tokens at ~340 tok/s of graphed decode take ≈ 63.8s, which is **93.6% of wall time**. Prefill, grammar masking, proxy hops and scheduling share the remaining ~4.4s, so chunked-prefill tuning or KV offload (peak KV is only 10%) can't buy much here.

![Stage 2 cg32 champion KV timeline](results/2026-12-13_T4_stage2b_cg32_vram9.4g/kv_timeline.png)

---

## Stage 2: Rejected levers

| Candidate (on Stage 1 proxy) | Engine | Load wall (s) | TPOT p50 | Avg out tok | Peak KV | Struct | Sem | Hollow | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| FP16 baseline | SGLang | 92.2 | 60.78ms | 112.8 | 10.0% | 100% | 90% | 10% | reference |
| FP16 baseline | vLLM | 145.1 | 92.84ms | 113.8 | 10.3% | 100% | 90% | 10% | reference |
| INT4 AWQ (Marlin) | vLLM | 115.8 | 79.89ms | 106.5 | 4.85% | 100% | 80% | **20%** | rejected |
| INT4 AWQ (`quant=awq`) | SGLang | 118.2 | 93.47ms | 95.5 | 4.50% | 100% | 75% | **25%** | rejected |
| Compact JSON | SGLang | 80.2 | 64.03ms | 92.0 | 9.5% | 80% | 70% | 10% + 4 loops | rejected |
| Compact JSON | vLLM | 136.4 | 108.91ms | 95.0 | 10.0% | 95% | **35%** | **60%** | rejected |

**INT4 AWQ.** The upside was real:
- Weights shrank from ~6.2 GB to ~1.95 GB, doubling KV capacity (87,552 → 182,096 tokens).
- vLLM's Turing `MarlinLinearKernel` gave +17.1% output tok/s on load (after correcting for 6.5% shorter outputs), plus 1.74× faster TPOT on low-batch evals.

On a 3B model, though, it silently broke numeric arguments in valid JSON. `eval_04` returned `threshold: null` instead of 6, and `eval_10` returned `window_minutes: 90` even though its own reasoning said "15-minute window". SGLang has no `sm_75` AWQ-Marlin path, so it fell back and got 53.8% slower; on T4, vLLM AWQ beats SGLang AWQ. For larger models, or workloads that are actually VRAM-starved, AWQ is often the right trade. Here FP16 already fits at 10% KV.

**Compact JSON** (no whitespace) cut output by 16–18%, then exposed an engine divergence:
- **SGLang** kept `": "`. It still picked 20/20 correct tools, but banning newlines after numbers trapped 4 threshold cases in loops like `25000000…` until the 256-token cap.
- **vLLM** removed every space. That pushed `Qwen2.5-3B` off its training distribution at token #4, and 11/20 cases collapsed onto the wrong tool. For example, `eval_19` called `scale_replicas` while its reasoning argued for `check_deploy_diff`.

---

## SGLang vs vLLM on T4 (`sm_75`), from server logs

| Subsystem | SGLang `1.0.0` | vLLM `0.35.0` | Impact |
| :--- | :--- | :--- | :--- |
| FP16 attention | native `flashinfer` | FA2 needs `sm_80+` → `TRITON_ATTN` | The 1.7–2.5× cross-engine FP16 gap is T4-specific; L4/A100 narrow it |
| Decode CUDA graphs | full graphs, but bs ≤ 8 by default under the cap (fixed by `cg32`) | piecewise, up to bs 256 | Within-engine gains hold across GPUs |
| INT4 AWQ kernel | unoptimized `quant=awq` (AWQ-Marlin needs `sm_80+`) | fused Turing `MarlinLinearKernel` | Flips the AWQ leaderboard: 115.8s vs 118.2s, eval TPOT 25.1 vs 69.9ms |
| Prefix cache | RadixAttention (`RustUnifiedTreeCore`) | block-level APC (`block_size=16`) | Both reach 95.4–95.8% hits once prompts are canonicalized |

---

## 3D replay ([`replay.html`](replay.html))

A single self-contained HTML file built with Three.js `InstancedMesh` and procedural Web Audio, with no build step. It replays four real SGLang T4 traces:

| Stage | Trace | Avg agent finish | Total run | Output speed | Cache reuse |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 0 · Raw Server | `s0b_xgrammar_sab_1` | 249.2s | 281.6s | 73 tok/s | 0.2% |
| 1 · + Memory Fix | `s1b_gate16_fifo_1` | 80.9s | 92.8s | 233 tok/s | 95.4% |
| 2 · + Fast Lanes | `s1b_gate16_continuum_1` | 58.8s | 91.5s | 237 tok/s | 95.4% |
| 3 · + GPU Lock | `s2b2_cg32_continuum_1` | 43.4s | 68.2s | 318 tok/s | 95.4% |

Each of the 64 agents is a triangle that evolves from Turn 0 to Turn 2. The agents move through 16 dock platforms (the GPU slots), and 32 pillars track the real KV-cache timeline. In Stage 3 you can click the core to open a 3D CUDA-graph view that contrasts eager fallback (bs ≤ 8) with full capture (bs 32). The replay leaves out engine names, vLLM and the rejected levers on purpose; this README covers them.

**Live:** [tettix.hans-yapweihan.workers.dev](https://tettix.hans-yapweihan.workers.dev), or open `replay.html` locally in any modern browser.

---

## Repository

| Path | What it is |
| :--- | :--- |
| [`proxy/`](proxy/) | Go gateway: `canonicalize.go`, `scheduler.go`, `main.go`, 10 `-race` tests |
| [`workload.py`](workload.py) | 64×3 agent workload, `--sabotage` switch, JSON schema, 20-case Two-Axis grader |
| [`bench.py`](bench.py) | Async SSE client: TTFT/TPOT/JCT, 0.5s `/metrics` poller, Two-Axis grading |
| [`mock_server.py`](mock_server.py) | Zero-GPU fake OpenAI SSE + `/metrics` server |
| [`scoreboard.py`](scoreboard.py) | Run folders → `scoreboard.md`/`.csv`, latency and KV charts |
| [`colab_runner.ipynb`](colab_runner.ipynb) | Colab T4/L4 runner for every stage (`0a`, `0b`, `1`, `1b`, `2a`, `2b`, `2b_cg32`) |
| [`replay.html`](replay.html) | 3D trace replay |
| [`results/`](results/) | Raw T4 runs: `.jsonl`, timelines, meta, server/proxy logs, scoreboards, charts |

Frozen before/after traces:
- **SGLang:** [`trace_before.jsonl`](results/2026-12-12_T4_stage0b_vram9.4g/trace_before.jsonl) (281.57s, 0.2% hits, 62.0% KV) → [`trace_after.jsonl`](results/2026-12-13_T4_stage2b_cg32_vram9.4g/trace_after.jsonl) (68.15s, 43.37s mean JCT, 95.4% hits, 10.0% KV).
- **vLLM:** [`trace_before_vllm.jsonl`](results/2026-12-12_T4_stage0b_vram9.4g/trace_before_vllm.jsonl) (690.75s, 0.0% hits, 62.0% KV) → [`trace_after_vllm.jsonl`](results/2026-12-13_T4_stage1b_vram9.4g/trace_after_vllm.jsonl) (145.66s, 97.14s mean JCT, 95.8% hits, 10.2% KV).

## Run it locally (no GPU)

```bash
# Go proxy tests
cd proxy && go test -race ./... && cd ..

# Python offline checks
python3 workload.py --check && python3 bench.py --check && python3 scoreboard.py --check

# Rebuild a scoreboard and its charts from committed results
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scoreboard.py --dir results/2026-12-13_T4_stage1b_vram9.4g
```

End-to-end smoke test (three terminals):

```bash
python3 mock_server.py --port 8000
cd proxy && go run . --listen :8080 --upstream http://127.0.0.1:8000 --max-inflight 4
.venv/bin/python bench.py --url http://127.0.0.1:8080 --sessions 8 --turns 3 --concurrency 8 --sabotage --strict-json
```

For real GPU runs, open [`colab_runner.ipynb`](colab_runner.ipynb) on a T4 (or L4) and set `STAGE`.

## References

- Continuum, multi-turn agent session scheduling: [arXiv:2511.02230](https://arxiv.org/abs/2511.02230)
- Two-Axis constrained-decoding evaluation ("Hollow Rescue"): [arXiv:2609.23742](https://arxiv.org/abs/2609.23742)
- [SGLang](https://github.com/sgl-project/sglang) · [vLLM](https://github.com/vllm-project/vllm) · [xgrammar](https://github.com/mlc-ai/xgrammar) · [llguidance](https://github.com/guidance-ai/llguidance)

## License

[MIT](LICENSE)
