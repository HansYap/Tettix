| Run | Mode | N | Engine | Prec | Grammar | Sab | Wall(s) | JCT mean | JCT p95 | Out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TokHit% | PeakKV% | $/1M tok | Struct% | Sem% | Hollow% | Err |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang_s1b_eval_proxy_sab | eval | 1 | sglang | fp16 | xgrammar | yes | 25.7 | 15.99 | 25.54 | 113.3 | 134.01 | 2118.6 | 31.23 | 88.3 | 6.0 | 0.039 | 65.0 | 60.0 | 5.0 | 0 |
| sglang_s1b_gate16_continuum | load | 2 | sglang | fp16 | xgrammar | yes | 92.2 | 59.77 | 91.63 | 234.75 | 5677.09 | 61221.58 | 60.78 | 95.4 | 10.0 | 0.0141 | 69.55 | N/A | N/A | 0 |
| sglang_s1b_gate16_fifo | load | 2 | sglang | fp16 | xgrammar | yes | 90.05 | 78.27 | 89.71 | 240.85 | 20637.89 | 27722.02 | 59.24 | 95.4 | 11.0 | 0.0138 | 69.3 | N/A | N/A | 0 |
| vllm_s1b_eval_proxy_sab | eval | 1 | vllm | fp16 | xgrammar | yes | 36.8 | 23.14 | 36.7 | 78.0 | 276.3 | 4257.31 | 42.7 | 92.5 | 4.4 | 0.0559 | 70.0 | 65.0 | 5.0 | 0 |
| vllm_s1b_gate16_continuum | load | 2 | vllm | fp16 | xgrammar | yes | 145.05 | 97.19 | 142.37 | 150.7 | 15521.16 | 83797.16 | 92.84 | 95.8 | 10.3 | 0.0222 | 51.6 | N/A | N/A | 0 |
| vllm_s1b_gate16_fifo | load | 2 | vllm | fp16 | xgrammar | yes | 142.0 | 123.04 | 141.48 | 154.05 | 33981.4 | 40053.34 | 92.82 | 95.8 | 11.45 | 0.0217 | 50.75 | N/A | N/A | 0 |
