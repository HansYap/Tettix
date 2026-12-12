| Run                         | Mode | N   | Engine | Prec | Grammar    | Sab | Wall(s) | Out tok/s | TTFT p50 | TTFT p99 | TPOT p50 | TokHit% | PeakKV% | $/1M tok | Struct% | Sem% | Hollow% | Err |
| :-------------------------- | :--- | :-- | :----- | :--- | :--------- | :-- | ------: | --------: | -------: | -------: | -------: | ------: | ------: | -------: | ------: | ---: | ------: | --: |
| sglang_s0b_eval_llguidance  | eval | 1   | sglang | fp16 | llguidance | no  |    29.8 |      97.4 |   119.32 |  6097.72 |    31.89 |    89.5 |     5.0 |   0.0458 |    80.0 | 80.0 |     0.0 |   0 |
| sglang_s0b_eval_none        | eval | 1   | sglang | fp16 | none       | no  |    10.8 |      92.2 |   132.77 |  2066.71 |     32.9 |    89.5 |     5.0 |   0.0171 |     0.0 |  0.0 |     0.0 |   0 |
| sglang_s0b_eval_xgrammar    | eval | 1   | sglang | fp16 | xgrammar   | no  |    26.3 |     111.2 |    154.7 |  2127.46 |    31.73 |    89.5 |     5.0 |   0.0403 |    80.0 | 80.0 |     0.0 |   0 |
| sglang_s0b_llguidance_clean | load | 1   | sglang | fp16 | llguidance | no  |    86.2 |     238.6 |   257.26 |  3556.35 |    63.12 |    95.6 |    12.0 |   0.0131 |    64.6 |  N/A |     N/A |   0 |
| sglang_s0b_llguidance_sab   | load | 1   | sglang | fp16 | llguidance | yes |   281.8 |      72.9 |  1544.15 | 15208.45 |   199.72 |     0.2 |    62.0 |   0.0433 |    81.2 |  N/A |     N/A |   0 |
| sglang_s0b_xgrammar_clean   | load | 1   | sglang | fp16 | xgrammar   | no  |    84.2 |     244.5 |   275.23 |  3291.51 |    60.11 |    95.6 |    12.0 |   0.0128 |    63.5 |  N/A |     N/A |   0 |
| sglang_s0b_xgrammar_sab     | load | 2   | sglang | fp16 | xgrammar   | yes |   281.0 |     73.15 |   1568.8 | 14478.85 |   199.19 |     0.2 |    62.0 |   0.0432 |    81.5 |  N/A |     N/A |   0 |
| vllm_s0b_eval_llguidance    | eval | 1   | vllm   | fp16 | llguidance | no  |    39.4 |      71.3 |   249.69 |  5014.21 |    45.75 |    93.6 |     4.2 |   0.0606 |    80.0 | 75.0 |     5.0 |   0 |
| vllm_s0b_eval_none          | eval | 1   | vllm   | fp16 | none       | no  |    15.7 |      64.7 |   236.72 |  3037.84 |    44.78 |    93.6 |     3.8 |   0.0248 |     0.0 |  0.0 |     0.0 |   0 |
| vllm_s0b_eval_xgrammar      | eval | 1   | vllm   | fp16 | xgrammar   | no  |    38.3 |      73.8 |   245.67 |  4435.82 |    44.75 |    93.6 |     4.2 |   0.0589 |    80.0 | 75.0 |     5.0 |   0 |
| vllm_s0b_llguidance_clean   | load | 1   | vllm   | fp16 | llguidance | no  |   155.0 |     137.9 |  1003.99 |  7303.92 |   111.49 |    95.4 |    12.2 |   0.0235 |    60.9 |  N/A |     N/A |   0 |
| vllm_s0b_llguidance_sab     | load | 1   | vllm   | fp16 | llguidance | yes |   690.6 |      30.8 |   6899.0 | 45918.06 |    463.2 |     0.0 |    62.0 |    0.106 |    68.2 |  N/A |     N/A |   0 |
| vllm_s0b_xgrammar_clean     | load | 1   | vllm   | fp16 | xgrammar   | no  |   155.3 |     137.7 |   977.45 |  6327.62 |    110.1 |    95.4 |    12.2 |   0.0236 |    61.5 |  N/A |     N/A |   0 |
| vllm_s0b_xgrammar_sab       | load | 2   | vllm   | fp16 | xgrammar   | yes |   691.1 |      30.8 |  7248.24 | 44860.37 |   456.73 |     0.0 |   62.05 |   0.1061 |    67.2 |  N/A |     N/A |   0 |
