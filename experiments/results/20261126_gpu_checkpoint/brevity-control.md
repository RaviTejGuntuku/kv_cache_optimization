# GPU development comparison

Model: Qwen/Qwen3-4B; generated-token budget per document: 2048.
Baseline brevity prompt ablation: True.
One greedy run, reasoning off, no retries. Selected development tasks; not representative benchmark coverage.
Our adapter also limits each hole to 256 generated tokens and each document to 128 holes / 8,192 bytes. Deterministic emitted bytes are not model-generated tokens. Semantic quality is not established by this table.

| System | Valid | Invalid | No document | Unmeasured |
|---|---:|---:|---:|---:|
| plain | 1 | 2 | 0 | 1 |
| xgrammar | 3 | 0 | 0 | 1 |
| xgrammar_any_order | 2 | 0 | 0 | 2 |
| llguidance | 0 | 0 | 2 | 2 |

| Task | plain | xgrammar | xgrammar_any_order | llguidance |
|---|---|---|---|---|
| D13 | Valid | Valid | Valid | No document: TOKEN_LIMIT_EXCEEDED |
| benchmark-stress-35 | Invalid: additionalProperties, required | Valid | Valid | No document: oneOf rejected |
| benchmark-stress-12 | Invalid: type | Valid | Not measured | Not measured |
| benchmark-control-03 | Not measured | Not measured | Not measured | Not measured |

Validation-error details and independent analysis accompany this table. Raw source/binary hashes and package versions identify the exact implementation. Serial timings include cold setup and do not establish serving throughput.

## Our serial-path cost diagnostics

Mask preparation is currently lazy and included in total time; these are not warm serving measurements.

| Task | Holes | Summed input tokens | Generated tokens | Mask preparation (s) | Total (s) |
|---|---:|---:|---:|---:|---:|
