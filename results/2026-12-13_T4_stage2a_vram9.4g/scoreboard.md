| Run | Mode | N | Engine | Prec | Grammar | Sab | Wall(s) | JCT mean | JCT p95 | Out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TokHit% | PeakKV% | $/1M tok | Struct% | Sem% | Hollow% | Err |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang_s2a_awq_continuum | load | 2 | sglang | int4 | xgrammar | yes | 118.15 | 78.58 | 115.89 | 155.0 | 10726.94 | 68858.72 | 93.47 | 95.4 | 4.5 | 0.0182 | 80.45 | N/A | N/A | 0 |
| sglang_s2a_eval_awq | eval | 1 | sglang | int4 | xgrammar | yes | 56.6 | 33.54 | 55.95 | 52.6 | 227.51 | 2471.9 | 69.9 | 88.3 | 3.0 | 0.0859 | 100.0 | 75.0 | 25.0 | 0 |
| sglang_s2a_eval_fp16 | eval | 1 | sglang | fp16 | xgrammar | yes | 30.3 | 18.49 | 30.29 | 99.1 | 152.17 | 2670.57 | 35.52 | 88.3 | 6.0 | 0.0459 | 100.0 | 90.0 | 10.0 | 0 |
| vllm_s2a_awq_continuum | load | 2 | vllm | int4 | xgrammar | yes | 115.8 | 78.94 | 114.9 | 176.5 | 11221.99 | 66679.99 | 79.89 | 95.8 | 4.85 | 0.0178 | 73.2 | N/A | N/A | 0 |
| vllm_s2a_eval_awq | eval | 1 | vllm | int4 | xgrammar | yes | 23.9 | 15.46 | 23.6 | 120.6 | 254.41 | 4306.27 | 25.11 | 92.5 | 2.1 | 0.0362 | 100.0 | 80.0 | 20.0 | 0 |
| vllm_s2a_eval_fp16 | eval | 1 | vllm | fp16 | xgrammar | yes | 39.4 | 24.7 | 39.36 | 77.4 | 278.43 | 4075.88 | 43.66 | 92.5 | 4.3 | 0.0597 | 100.0 | 90.0 | 10.0 | 0 |
