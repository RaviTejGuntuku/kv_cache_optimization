# GPU development comparison

Model: Qwen/Qwen3-4B; generated-token budget per document: 2048.
Baseline brevity prompt ablation: False.
One greedy run, reasoning off, no retries. Selected development tasks; not representative benchmark coverage.
Our adapter also limits each hole to 256 generated tokens and each document to 128 holes / 8,192 bytes. Deterministic emitted bytes are not model-generated tokens. Semantic quality is not established by this table.

| System | Valid | Invalid | No document | Unmeasured |
|---|---:|---:|---:|---:|
| ours_local_masks | 15 | 0 | 0 | 0 |

| Task | ours_local_masks |
|---|---|
| D13 | Valid |
| benchmark-control-04 | Valid |
| benchmark-stress-35 | Valid |
| benchmark-control-13 | Valid |
| benchmark-stress-12 | Valid |
| benchmark-control-03 | Valid |
| benchmark-control-09 | Valid |
| benchmark-stress-26 | Valid |
| T02 | Valid |
| T05 | Valid |
| T06 | Valid |
| T08 | Valid |
| T10 | Valid |
| T11 | Valid |
| T18 | Valid |

Validation-error details and independent analysis accompany this table. Raw source/binary hashes and package versions identify the exact implementation. Serial timings include cold setup and do not establish serving throughput.

## Our serial-path cost diagnostics

Mask preparation is currently lazy and included in total time; these are not warm serving measurements.

| Task | Holes | Summed input tokens | Generated tokens | Mask preparation (s) | Total (s) |
|---|---:|---:|---:|---:|---:|
| D13 | 11 | 10072 | 57 | 0.27 | 5.46 |
| benchmark-control-04 | 7 | 2844 | 14 | 0.01 | 2.01 |
| benchmark-stress-35 | 11 | 15462 | 305 | 5.31 | 26.00 |
| benchmark-control-13 | 9 | 3322 | 29 | 0.00 | 3.03 |
| benchmark-stress-12 | 57 | 414472 | 500 | 14.52 | 82.42 |
| benchmark-control-03 | 4 | 1131 | 14 | 0.00 | 1.67 |
| benchmark-control-09 | 41 | 34207 | 158 | 0.04 | 11.07 |
| benchmark-stress-26 | 12 | 11843 | 34 | 0.60 | 4.55 |
| T02 | 7 | 3025 | 62 | 0.00 | 3.86 |
| T05 | 8 | 6150 | 26 | 0.31 | 2.93 |
| T06 | 5 | 3423 | 34 | 0.00 | 4.20 |
| T08 | 14 | 24698 | 100 | 2.31 | 14.02 |
| T10 | 19 | 29541 | 95 | 0.33 | 8.07 |
| T11 | 18 | 27299 | 78 | 0.77 | 7.63 |
| T18 | 22 | 37049 | 103 | 1.52 | 22.76 |
