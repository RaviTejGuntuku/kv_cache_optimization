# v18 open-key implementation smoke

Status: queued as remote PID 52404 after 21 Linux tests passed; no model results yet. Source snapshot: `d6b80884`.
The local full regression suite passed 189 tests; the workbench HTTP key/value
handoff also passed. These checks do not establish live-model completion.

The remote script runs unchanged original T02 and T07, prefix prompts, greedy
Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, reasoning off,
2,048 document model tokens, 8,192 output bytes, no retries. Numeric profile:
16 significant digits and nonzero orders -12 through 12. Original reference
answers are never passed to the model. Schema conformance is primary; the stored
semantic rubrics remain separate diagnostics.

The v18 client/compiler/runtime uses the already loaded v17 diagnostic mask/model
backend after the frozen five-task collection comparison finishes. The mask
protocol and mask-server implementation are unchanged between these snapshots.
This avoids another model reload and does not modify either earlier comparison.

Remote snapshot: `/root/kv_cache_research/open-keys-v18-snapshot`.
Raw result: `experiments/results/pilot_20261126_open_keys/comparison.json` within
that snapshot. Sync raw results and logs to the Mac before independent analysis.
This is a serial correctness pilot, not a serving-throughput measurement.

## Completed result

`comparison.json` and `pilot.log` are synced; `analysis.json` independently checks
both rows. T07 completes with a schema-valid document (34 model tokens), including
an unsupported numeric fact; its semantic rubric fails. T02 reports
`EVIDENCE_MISSING` at `/thermals_encountered_count` (67 tokens). Thus this pilot is
**1/2 valid completions, zero invalid completed outputs**, not 2/2. Neither request
failed with a key-collision error. The native key-exclusion tests, not these two
model samples alone, establish the exercised key-masking behavior.
