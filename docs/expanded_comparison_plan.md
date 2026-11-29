# Expanded 72-task development comparison

Inspect the suite at http://127.0.0.1:8771/expanded-comparison when the local viewer is running. The frozen manifest is [tasks.json](../experiments/specs/expanded_comparison/tasks.json), with [selection and exclusion notes](../experiments/specs/expanded_comparison/README.md).

## Scope

72 tasks: 23 BenchSON, 24 mdonigian, 15 original headroom, the additional D13 anchor, and 9 authored stress cases. All 15 previous tasks are retained. 45 requests are original benchmark prompts; 27 are labeled authored requests. This is development evaluation, not heldout benchmark coverage. No new ExtractBench semantic task is claimed without its verified source document.

All 72 generation tasks have valid reference instances; 224 saved probes are independently checked. Expected compiler rejection is metadata, not a reason to disable baseline generation. Archived dialect and malformed-schema source candidates remain listed separately.

## Generation budgets—not timeouts

| Limit | Value | Meaning |
|---|---:|---|
| Model-generated tokens/document |8192|Includes all our hole answers; deterministic structure is not model-generated tokens|
| Tokens per hole, ours |1024|A separate limit inside the document token budget|
| Model context |32,768 tokens|Each prompt plus reserved response must fit; no silent context truncation|
| Output size, ours |32,768 bytes|Declared construction bound|
| Model holes, ours |128|Maximum learned handoffs/document|
| Numeric profile, ours |16 significant digits; order -12 through 12|Explicit constructor profile|

JSONformer retains its native maximum array length 10 and string/number limit 256 tokens. Its internal numeric retries remain enabled and recorded. There are no outer document retries. Compilation has no fixed timeout; resource-stopped and unfinished cases remain distinct from unsupported or unsatisfiable schemas.

## Run sequence and billing

A new two-hour session was explicitly approved. RTX 4090 pod `liz35xa7714j2u` resumed at 2026-11-27 05:18:44 UTC (November 26, 23:18:44 Chicago), $0.89/hour plus storage. Guard deadline: 07:18:44 UTC (November 27, 01:18:44 Chicago). Maximum authorized GPU compute charge: $1.78, excluding storage. Guard remains enabled. Setup is inside this elapsed session budget.

1. Rebuild the current compiler/runtime on the resumed container; run native and Python checks.
2. Pilot T07 and B-kb_831_Normalized through the real measurement path.
3. One broad pass of all 72 tasks through ours/full, plain, XGrammar fixed, XGrammar any-order, strict llguidance, and JSONformer: 432 task/method attempts. Save after every result.
4. If time remains, separately label additional prompt/timing runs. Otherwise retain pending rows and stop; do not relabel an interrupted session as 72 failures or claim a completed sweep.

The previous 15-task/three-repetition/six-method measurements totaled 3010 seconds. Linear scaling estimates 80 minutes for this one-pass sweep, excluding setup and harder-task uncertainty. Token-exhaustion cases can dominate time. This is an estimate, not a completion guarantee. A single broad pass does not supply warm-latency medians or statistical confidence; those require subsequent repetitions.

CPU preflight: 69/72 compiled, all 69 passed native loading/initial execution. T20 rejects array-containing record uniqueness; headroom31/40 reject unproved oneOf exclusivity. This is not model-generation evidence. [Audit](../experiments/results/20261126_expanded_cpu/).
