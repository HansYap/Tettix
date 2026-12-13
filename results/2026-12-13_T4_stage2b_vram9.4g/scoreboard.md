| Run | Mode | N | Engine | Prec | Grammar | Sab | Wall(s) | JCT mean | JCT p95 | Out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TokHit% | PeakKV% | $/1M tok | Struct% | Sem% | Hollow% | Err |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang_s2b_compact_continuum | load | 2 | sglang | fp16 | xgrammar | yes | 80.2 | 50.99 | 78.66 | 220.45 | 1861.72 | 59066.56 | 64.03 | 95.4 | 9.5 | 0.0123 | 88.8 | N/A | N/A | 0 |
| sglang_s2b_eval_compact | eval | 1 | sglang | fp16 | xgrammar | yes | 29.7 | 16.03 | 26.93 | 101.2 | 168.25 | 2156.79 | 31.27 | 88.3 | 6.0 | 0.045 | 80.0 | 70.0 | 10.0 | 0 |
| vllm_s2b_compact_continuum | load | 2 | vllm | fp16 | xgrammar | yes | 136.4 | 93.48 | 135.75 | 133.6 | 7569.51 | 72385.19 | 108.91 | 95.8 | 10.0 | 0.021 | 85.4 | N/A | N/A | 0 |
| vllm_s2b_eval_compact | eval | 1 | vllm | fp16 | xgrammar | yes | 43.0 | 24.54 | 42.43 | 71.9 | 287.81 | 4309.61 | 46.27 | 92.5 | 4.4 | 0.065 | 95.0 | 35.0 | 60.0 | 0 |
