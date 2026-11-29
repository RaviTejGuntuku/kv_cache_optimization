# Conformance-only policy smoke

Status: completed with a backend timeout; **0/1 completed documents**, no
invalid completed output. Frozen source `b8319001`, artifact v20. Raw output and
logs were synced to the Mac before analysis.

T08 generated 117 model tokens before failing with `MODEL_BACKEND_ERROR`
(600-second HTTP read timeout), after 846.85 seconds total. It passed the earlier
source-grounded abstention point and reached `/field_notes`, whose schema is
`{"type":"string","maxLength":2000}`. Process inspection showed the native mask
server consuming CPU and approximately 10 GB RAM while GPU utilization was zero;
this points to mask preparation as the bottleneck. The current counter-product
DFA materializes token transitions and byte-budget tables per state. This needs
an exact, more compact implementation, not a claim of conformance success.

First task: unchanged original T08. Qwen3-8B revision
`b968826d9c46dd6066d109eabc6255188de91218`, greedy, reasoning off, 2,048 model tokens,
8,192 output bytes, 16 significant decimal digits and orders -12 through 12.
No retries. New prompt policy and mask policy are both labeled `conformance_only`:
semantic-abstention tokens are unavailable, and the model may choose a valid
value when facts are missing. This can sacrifice semantic accuracy. It is not
an improvement to be silently substituted into source-grounded results.

The frozen source-grounded T08 run failed with `EVIDENCE_MISSING` at
`/lab_analysis/xrf_strontium_ppm`, after completing a record-uniqueness hole. That
was a failed completion, not an emitted schema violation. The new condition tests
whether removing that semantic-abstention policy permits completion; it does not
isolate prompt wording from the failure-language change.

Remote snapshot: `/root/kv_cache_research/conformance-v20-snapshot`.
Raw output: `experiments/results/pilot_20261126_conformance_policy/comparison.json`
within that snapshot. Sync raw data before independent analysis. The backend stays
available afterward for the workbench; lifecycle protection remains enabled.
