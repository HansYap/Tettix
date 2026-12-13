| Run                         | Mode | N   | Engine | Prec | Grammar  | Sab | Wall(s) | Out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TokHit% | PeakKV% | $/1M tok | Struct% | Sem% | Hollow% | Err |
| :-------------------------- | :--- | :-- | :----- | :--- | :------- | :-- | ------: | --------: | -------: | -------: | -------: | ------: | ------: | -------: | ------: | ---: | ------: | --: |
| sglang_s1_burst32_continuum | load | 1   | sglang | fp16 | xgrammar | yes |   108.6 |     199.5 | 11060.01 | 17759.78 |    55.89 |    95.4 |     9.0 |   0.0166 |    69.8 |  N/A |     N/A |   0 |
| sglang_s1_burst32_fifo      | load | 1   | sglang | fp16 | xgrammar | yes |    57.2 |     378.2 |    506.3 |  4047.68 |    74.54 |    95.3 |    17.0 |   0.0088 |    69.8 |  N/A |     N/A |   0 |
| sglang_s1_canon_only        | load | 2   | sglang | fp16 | xgrammar | yes |    86.5 |    250.55 |   263.17 |  3100.48 |    57.98 |    95.4 |    11.0 |   0.0132 |    69.3 |  N/A |     N/A |   0 |
| sglang_s1_eval_proxy        | eval | 1   | sglang | fp16 | xgrammar | no  |    25.3 |     115.5 |   131.23 |  2021.94 |    31.14 |    89.5 |     5.0 |   0.0388 |    85.0 | 85.0 |     0.0 |   0 |
| sglang_s1_full_proxy        | load | 2   | sglang | fp16 | xgrammar | yes |  110.25 |    196.55 |  1782.47 | 12010.94 |    56.16 |    95.4 |     9.0 |   0.0169 |   69.55 |  N/A |     N/A |   0 |
| vllm_s1_burst32_continuum   | load | 1   | vllm   | fp16 | xgrammar | yes |   163.8 |     133.5 | 17575.73 | 25146.66 |    84.87 |    95.8 |     9.1 |   0.0251 |    51.6 |  N/A |     N/A |   0 |
| vllm_s1_burst32_fifo        | load | 1   | vllm   | fp16 | xgrammar | yes |   127.7 |     171.2 |  3165.05 |  8846.28 |   155.25 |    95.8 |    18.1 |   0.0196 |    50.5 |  N/A |     N/A |   0 |
| vllm_s1_canon_only          | load | 2   | vllm   | fp16 | xgrammar | yes |   146.1 |    149.65 |  1210.86 |  5995.07 |    95.46 |    95.8 |    11.4 |   0.0224 |   51.05 |  N/A |     N/A |   0 |
| vllm_s1_eval_proxy          | eval | 1   | vllm   | fp16 | xgrammar | no  |    36.8 |      77.0 |    227.1 |  3880.48 |    43.79 |    93.6 |     4.2 |   0.0565 |    80.0 | 75.0 |     5.0 |   0 |
| vllm_s1_full_proxy          | load | 2   | vllm   | fp16 | xgrammar | yes |   164.5 |    132.95 |  3943.43 | 15631.36 |    84.94 |    95.8 |     9.1 |   0.0252 |   51.85 |  N/A |     N/A |   0 |
