# Head variants in runs/night1 at step 1526 (25.00M training tokens)

agree_k: head k's guess equals the base model's greedy token. alpha_k: chance the draft is accepted in sampling mode. tokens/pass @k: greedy tokens per verification pass with a k-token draft.

## heldout (32,640 positions)

| variant | agree_1 | agree_2 | agree_3 | agree_4 | alpha_1 | alpha_2 | alpha_3 | alpha_4 | tokens/pass @1 | tokens/pass @2 | tokens/pass @3 | tokens/pass @4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw_ce | 0.279 | 0.134 | 0.094 | 0.075 | 0.278 | 0.151 | 0.119 | 0.106 | 1.28 | 1.33 | 1.34 | 1.34 |
| self_ce | 0.293 | 0.146 | 0.102 | 0.084 | 0.282 | 0.156 | 0.122 | 0.109 | 1.29 | 1.35 | 1.37 | 1.37 |
| teacher_kl | 0.279 | 0.136 | 0.095 | 0.077 | 0.274 | 0.151 | 0.120 | 0.106 | 1.28 | 1.33 | 1.35 | 1.35 |
| teacher_kl_ml | 0.318 | 0.176 | 0.120 | 0.096 | 0.308 | 0.179 | 0.137 | 0.120 | 1.32 | 1.39 | 1.41 | 1.41 |
| teacher_kl_deep | 0.307 | 0.154 | 0.106 | 0.084 | 0.299 | 0.165 | 0.128 | 0.111 | 1.31 | 1.37 | 1.39 | 1.40 |

## gen_wikitext (25,884 positions)

| variant | agree_1 | agree_2 | agree_3 | agree_4 | alpha_1 | alpha_2 | alpha_3 | alpha_4 | tokens/pass @1 | tokens/pass @2 | tokens/pass @3 | tokens/pass @4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw_ce | 0.396 | 0.167 | 0.099 | 0.077 | 0.274 | 0.117 | 0.078 | 0.064 | 1.40 | 1.49 | 1.51 | 1.52 |
| self_ce | 0.413 | 0.178 | 0.109 | 0.081 | 0.305 | 0.128 | 0.084 | 0.068 | 1.41 | 1.52 | 1.54 | 1.55 |
| teacher_kl | 0.399 | 0.168 | 0.102 | 0.079 | 0.268 | 0.118 | 0.079 | 0.065 | 1.40 | 1.50 | 1.52 | 1.53 |
| teacher_kl_ml | 0.462 | 0.235 | 0.137 | 0.100 | 0.308 | 0.148 | 0.095 | 0.075 | 1.46 | 1.60 | 1.63 | 1.64 |
| teacher_kl_deep | 0.448 | 0.190 | 0.114 | 0.085 | 0.301 | 0.131 | 0.085 | 0.068 | 1.45 | 1.57 | 1.60 | 1.60 |

## gen_gsm8k (24,561 positions)

| variant | agree_1 | agree_2 | agree_3 | agree_4 | alpha_1 | alpha_2 | alpha_3 | alpha_4 | tokens/pass @1 | tokens/pass @2 | tokens/pass @3 | tokens/pass @4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw_ce | 0.601 | 0.348 | 0.231 | 0.166 | 0.509 | 0.255 | 0.156 | 0.107 | 1.60 | 1.86 | 1.94 | 1.97 |
| self_ce | 0.619 | 0.359 | 0.239 | 0.176 | 0.532 | 0.267 | 0.160 | 0.109 | 1.62 | 1.89 | 1.98 | 2.01 |
| teacher_kl | 0.613 | 0.356 | 0.236 | 0.170 | 0.513 | 0.257 | 0.157 | 0.105 | 1.61 | 1.88 | 1.97 | 2.00 |
| teacher_kl_ml | 0.644 | 0.411 | 0.294 | 0.217 | 0.546 | 0.311 | 0.200 | 0.136 | 1.64 | 1.96 | 2.10 | 2.15 |
| teacher_kl_deep | 0.644 | 0.399 | 0.270 | 0.202 | 0.554 | 0.297 | 0.185 | 0.122 | 1.64 | 1.95 | 2.08 | 2.12 |

## gen_mmlu_pro (23,825 positions)

| variant | agree_1 | agree_2 | agree_3 | agree_4 | alpha_1 | alpha_2 | alpha_3 | alpha_4 | tokens/pass @1 | tokens/pass @2 | tokens/pass @3 | tokens/pass @4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw_ce | 0.329 | 0.124 | 0.085 | 0.071 | 0.252 | 0.087 | 0.054 | 0.044 | 1.33 | 1.39 | 1.40 | 1.41 |
| self_ce | 0.343 | 0.121 | 0.090 | 0.068 | 0.270 | 0.093 | 0.060 | 0.048 | 1.34 | 1.40 | 1.41 | 1.42 |
| teacher_kl | 0.338 | 0.126 | 0.089 | 0.069 | 0.253 | 0.087 | 0.056 | 0.045 | 1.34 | 1.40 | 1.41 | 1.42 |
| teacher_kl_ml | 0.378 | 0.197 | 0.112 | 0.094 | 0.289 | 0.130 | 0.065 | 0.054 | 1.38 | 1.46 | 1.48 | 1.50 |
| teacher_kl_deep | 0.376 | 0.158 | 0.094 | 0.068 | 0.289 | 0.101 | 0.057 | 0.044 | 1.38 | 1.45 | 1.47 | 1.48 |

## gen_supergpqa (24,516 positions)

| variant | agree_1 | agree_2 | agree_3 | agree_4 | alpha_1 | alpha_2 | alpha_3 | alpha_4 | tokens/pass @1 | tokens/pass @2 | tokens/pass @3 | tokens/pass @4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw_ce | 0.333 | 0.129 | 0.083 | 0.066 | 0.250 | 0.087 | 0.054 | 0.043 | 1.33 | 1.40 | 1.41 | 1.42 |
| self_ce | 0.342 | 0.131 | 0.088 | 0.065 | 0.268 | 0.095 | 0.060 | 0.047 | 1.34 | 1.41 | 1.42 | 1.43 |
| teacher_kl | 0.338 | 0.130 | 0.089 | 0.065 | 0.250 | 0.088 | 0.056 | 0.043 | 1.34 | 1.40 | 1.42 | 1.42 |
| teacher_kl_ml | 0.373 | 0.196 | 0.112 | 0.090 | 0.282 | 0.124 | 0.065 | 0.051 | 1.37 | 1.46 | 1.48 | 1.49 |
| teacher_kl_deep | 0.377 | 0.160 | 0.088 | 0.064 | 0.284 | 0.100 | 0.057 | 0.043 | 1.38 | 1.45 | 1.47 | 1.48 |

Training cost: 5.25 h for 5 variants together, 1,323 tokens/s, peak memory 9.38 GiB, stopped: finished, base model unchanged: True.
