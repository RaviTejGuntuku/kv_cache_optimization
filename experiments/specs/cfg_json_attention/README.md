# CFG / JSON attention capture implementation

Canonical design: [study document](../../../docs/cfg-json-attention-correlation.md).
User explicitly authorized implementation, RunPod pilot, study, local retrieval,
and website graphs on 2026-10-20. Session-specific billing authorization remains
separate. No Vista submission. Do not disturb another running study.

Latest overrides: no output-token cap; stop only at EOS, model context limit,
wall-time or storage safety boundary. Pilot is 10–30 minutes. Total billed target
2–3 hours, hard limit 3 h 15 min. Unconstrained tasks first; drop constrained arm
before dropping tasks. Never relabel cutoffs or invalid generations as success.

Raw per-step capture: all layer/query-head attention rows, original output logits,
input/emitted token IDs and timing. No eviction. Parser and analysis run on the Mac
after raw sync; guard remains enabled. Freeze task schemas and prompts before GPU
runs. Independent jsonschema validation treats format as annotation.

Success gates: static observer tests; CUDA capture shapes/finite values/attention
row sums; identical-prefix raw outputs in both modes; completed EOS tasks checked
independently; checksum verification before local analysis; honest viewer coverage.

Pilot 20261020T122400Z: all raw hashes and capture alignment passed. Locks A/B
reached EOS and independently passed, with 468/468 raw attention/logit array pairs
identical. Radio reached EOS but repeated `type` and omitted required `mode`;
retained as a failure. Main prompt v2 makes the existing no-duplicate-keys observer
contract explicit for all tasks and modes. Pilot and main are separate datasets.

Main run 20261020T123200Z: all five conditions in both modes reached EOS and
passed independent JSON Schema validation plus the no-duplicate-key contract.
There were 2,634 captured steps (1,317 per mode), spanning all 36 layers and 32
query heads. Outputs were identical within all five pairs; all 2,634 paired
attention/logit array comparisons were byte-identical (1,317 of each type).
The study runner completed in 249.4 seconds; the billed session, including setup,
pilot and raw download, lasted about 21 minutes. New pod k9ip2ir4gulcvo stopped
at 12:42:34Z; guard remains enabled for automatic cleanup. Existing pod untouched.

Raw data: `experiments/results/20261020T123200Z__cfg_attention_study/`.
Local outputs: `analysis/measured.json`, `analysis/heads/`,
`analysis/comparison.json`, and `analysis/prediction.json`.
The website displays actual measurements, not the synthetic capture example.
