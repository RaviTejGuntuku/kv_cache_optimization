# GPU development comparison

Model: Qwen/Qwen3-4B; generated-token budget per document: 2048.
Baseline brevity prompt ablation: False.
One greedy run, reasoning off, no retries. Selected development tasks; not representative benchmark coverage.
Our adapter also limits each hole to 256 generated tokens and each document to 128 holes / 8,192 bytes. Deterministic emitted bytes are not model-generated tokens. Semantic quality is not established by this table.

| System | Valid | Invalid | No document | Unmeasured |
|---|---:|---:|---:|---:|
| ours_local_masks | 3 | 0 | 0 | 12 |

| Task | ours_local_masks |
|---|---|
| D13 | Valid |
| benchmark-control-04 | Not measured |
| benchmark-stress-35 | Valid |
| benchmark-control-13 | Not measured |
| benchmark-stress-12 | Valid |
| benchmark-control-03 | Not measured |
| benchmark-control-09 | Not measured |
| benchmark-stress-26 | Not measured |
| T02 | Not measured |
| T05 | Not measured |
| T06 | Not measured |
| T08 | Not measured |
| T10 | Not measured |
| T11 | Not measured |
| T18 | Not measured |

Validation-error details and independent analysis accompany this table. Raw source/binary hashes and package versions identify the exact implementation. Serial timings include cold setup and do not establish serving throughput.

## Our serial-path cost diagnostics

Mask preparation is currently lazy and included in total time; these are not warm serving measurements.

| Task | Holes | Summed input tokens | Generated tokens | Mask preparation (s) | Total (s) |
|---|---:|---:|---:|---:|---:|
| D13 | 11 | 10072 | 57 | 0.27 | 5.41 |
| benchmark-stress-35 | 11 | 15462 | 305 | 152.75 | 173.33 |
| benchmark-stress-12 | 57 | 414472 | 500 | 21.66 | 90.05 |
