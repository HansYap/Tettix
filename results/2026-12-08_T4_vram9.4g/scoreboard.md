| Run | Mode | N | Engine | Prec | Grammar | Sab | Wall(s) | Out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TokHit% | PeakKV% | $/1M tok | Struct% | Sem% | Hollow% | Err |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang_p1_clean | load | 2 | sglang | fp16 | none | no | 68.15 | 227.85 | 196.32 | 3405.39 | 62.66 | 95.6 | 12.0 | 0.0105 | 57.3 | N/A | N/A | 0 |
| sglang_p1_sab | load | 2 | sglang | fp16 | none | yes | 274.5 | 58.55 | 1588.73 | 14753.64 | 252.03 | 0.2 | 62.0 | 0.0425 | 64.35 | N/A | N/A | 0 |
| vllm_p1_clean | load | 2 | vllm | fp16 | none | no | 130.4 | 126.5 | 545.61 | 5125.39 | 115.29 | 95.4 | 12.2 | 0.02 | 61.5 | N/A | N/A | 0 |
| vllm_p1_sab | load | 2 | vllm | fp16 | none | yes | 668.3 | 26.4 | 4888.06 | 43019.44 | 555.61 | 0.0 | 61.85 | 0.1032 | 60.4 | N/A | N/A | 0 |
