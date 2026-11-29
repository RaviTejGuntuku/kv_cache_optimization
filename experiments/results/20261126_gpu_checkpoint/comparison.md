# GPU development comparison

Model: Qwen/Qwen3-4B; generated-token budget per document: 2048.
Baseline brevity prompt ablation: False.
One greedy run, reasoning off, no retries. Selected development tasks; not representative benchmark coverage.
Our adapter also limits each hole to 256 generated tokens and each document to 128 holes / 8,192 bytes. Deterministic emitted bytes are not model-generated tokens. Semantic quality is not established by this table.

| System | Valid | Invalid | No document | Unmeasured |
|---|---:|---:|---:|---:|
| ours_local_masks | 15 | 0 | 0 | 0 |
| plain | 13 | 1 | 1 | 0 |
| xgrammar | 12 | 1 | 2 | 0 |
| xgrammar_any_order | 13 | 1 | 1 | 0 |
| llguidance | 7 | 0 | 8 | 0 |

| Task | ours_local_masks | plain | xgrammar | xgrammar_any_order | llguidance |
|---|---|---|---|---|---|
| D13 | Valid | Valid | Valid | Valid | No document: TOKEN_LIMIT_EXCEEDED |
| benchmark-control-04 | Valid | Valid | Valid | Valid | Valid |
| benchmark-stress-35 | Valid | Invalid: additionalProperties, pattern, required | Invalid: pattern | Invalid: pattern | No document: oneOf rejected |
| benchmark-control-13 | Valid | Valid | Valid | Valid | Valid |
| benchmark-stress-12 | Valid | No document: TOKEN_LIMIT_EXCEEDED | No document: TOKEN_LIMIT_EXCEEDED | No document: TOKEN_LIMIT_EXCEEDED | No document: oneOf rejected |
| benchmark-control-03 | Valid | Valid | No document: TOKEN_LIMIT_EXCEEDED | Valid | No document: TOKEN_LIMIT_EXCEEDED |
| benchmark-control-09 | Valid | Valid | Valid | Valid | Valid |
| benchmark-stress-26 | Valid | Valid | Valid | Valid | No document: oneOf rejected |
| T02 | Valid | Valid | Valid | Valid | Valid |
| T05 | Valid | Valid | Valid | Valid | No document: Unimplemented keys: ["uniqueItems"] |
| T06 | Valid | Valid | Valid | Valid | No document: Unimplemented keys: ["if", "then"] |
| T08 | Valid | Valid | Valid | Valid | No document: Unimplemented keys: ["uniqueItems"] |
| T10 | Valid | Valid | Valid | Valid | Valid |
| T11 | Valid | Valid | Valid | Valid | Valid |
| T18 | Valid | Valid | Valid | Valid | Valid |

Validation-error details and independent analysis accompany this table. Raw source/binary hashes and package versions identify the exact implementation. Serial timings include cold setup and do not establish serving throughput.

## Our serial-path cost diagnostics

Mask preparation is currently lazy and included in total time; these are not warm serving measurements.

| Task | Holes | Summed input tokens | Generated tokens | Mask preparation (s) | Total (s) |
|---|---:|---:|---:|---:|---:|
| D13 | 11 | 10072 | 57 | 0.17 | 4.66 |
| benchmark-control-04 | 7 | 2844 | 14 | 0.00 | 1.61 |
| benchmark-stress-35 | 11 | 15462 | 305 | 84.48 | 101.34 |
| benchmark-control-13 | 9 | 3322 | 29 | 0.00 | 2.34 |
| benchmark-stress-12 | 57 | 414472 | 500 | 17.12 | 78.88 |
| benchmark-control-03 | 4 | 1131 | 14 | 0.00 | 1.32 |
| benchmark-control-09 | 41 | 34207 | 158 | 0.02 | 10.31 |
| benchmark-stress-26 | 12 | 11843 | 34 | 0.49 | 3.79 |
| T02 | 7 | 3025 | 62 | 0.00 | 3.22 |
| T05 | 8 | 6150 | 26 | 0.22 | 2.43 |
| T06 | 5 | 3423 | 34 | 0.00 | 3.36 |
| T08 | 14 | 24698 | 100 | 3.16 | 13.68 |
| T10 | 19 | 29541 | 95 | 0.29 | 6.96 |
| T11 | 18 | 27299 | 78 | 0.68 | 6.90 |
| T18 | 22 | 37049 | 103 | 1.59 | 19.01 |
