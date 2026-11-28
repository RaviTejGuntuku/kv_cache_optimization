# Resuming the 53 incomplete requests

The user authorized continuing the saved incomplete requests, without a
generated-token cap, on November 13, 2026. The platform was changed from RunPod
to TACC at the user's request before any RunPod continuation began. The new
RunPod pod was stopped after syncing its setup files; it is not an experiment
cohort.

Resume the exact saved token prefixes from
`20261112T203524Z__structured_generation_headroom_full`: 39 incomplete final
outputs and 14 incomplete reasoning phases. Preserve model revisions, BF16
weights, SDPA, original sampling settings, normalized backend schemas and
property-order settings. This experiment measures continuation, not a proposed
decoder fix. Reconstruct KV state by prefilling the original input and generated
tokens. For incomplete reasoning, continue through the original reasoning
boundary and then request the final answer using the original conversation
construction. One request has a **300-second wall timeout**, including resumed
reasoning and final generation, and no generated-token cap. The architecture's
context boundary remains a distinct stopping outcome.

Original GPU RNG states were not recorded. New deterministic per-attempt,
per-phase seeds are recorded. The GPU/software platform differs from the
original MI355X run. These are reproducible continuations conditional on saved
prefixes, not an exact reconstruction of the original run's hypothetical future.

The runner records added token IDs by phase, the combined final text, reason for
stopping, wall time, model context limit, original record hash, seeds and GPU/job
identity. Checkpoints are published every ten seconds. Stop outcomes distinguish
EOS, wall timeout, context exhaustion and runtime failure. Only after retrieval
and inventory verification on the Mac does independent scoring classify a final
output as schema-valid, JSON-invalid or schema-invalid. Reaching EOS alone is
not successful task completion. An unfinished reasoning phase has no final
document to score.

The 30-minute one-node `gh-dev` pilot includes the Mistral-7B XGrammar shape
whitespace loop (`aa124ceef39059fd4436d5aa`), Qwen3-8B unconstrained course-plan
reasoning (`92cc5e68d9a47a92de394e39`) and Mistral-Small-24B llguidance symbol
regex loop (`9fe884c27934faaf331932b7`). Use the same 300-second timeout. Pass
requires exact source-prefix/checksum preservation, pinned runtime, no runtime
failure, no artificial token cap, complete immutable records for all three
requests and verified transfer to the Mac. Timeout is a valid pilot outcome.

After the pilot passes, allocate three GH200 nodes on `gh-dev` for 1h55m. Shard
the 53 requests deterministically across workers and load models once per
worker. The five-minute timeout gives a worst-case request budget of 90 minutes
per worker, plus model-loading and setup time. Seal each worker's raw
records, pull them directly into a new local run directory, verify all hashes,
and score locally. Preserve remote artifacts until local verification succeeds.

Report completion probability only descriptively for this one continuation per
saved prefix. Report additional tokens/time to valid completion and compare
against the prior 46 likely-loop / seven-indeterminate classifications. Requests
still running at five minutes are right-censored; they are not proved infinite.

## Execution status

Vista pilot **1142087** completed on November 13. The sealed run
`20261113T174406Z__schema_continuations_pilot` was retrieved to the Mac and passed
inventory, prefix, seed, timeout and independent scoring checks. There were no
runtime failures. The two final-output loops exhausted 300 seconds after 10,774
and 13,587 added tokens. The course-plan reasoning case terminated after 578
additional reasoning tokens and 618 final tokens, but the output failed the
original schema. Pilot records are a separate cohort, not pooled with the full
run.

After that verified gate, full job **1142189** was initially submitted on `gh`
with two GH200 nodes for three hours. While it was still pending, it was moved
to `gh-dev` with three GH200 nodes for 1h55m: the normal queue had 683 pending
jobs, our job ranked 460 by priority, and no start estimate was available. The
request timeout, model settings and source prefixes are unchanged. Its run ID is
`20261113T180247Z__schema_continuations_full`. The Mac controller monitors the
job, retrieves sealed artifacts and verifies/scores them locally. Connection
loss does not cancel the Slurm job; monitoring waits for a renewed authenticated
connection and remembers the full job ID to avoid duplicate submissions.


Full job **1142189** completed and all **109** inventoried raw artifacts were
synced to the Mac and checksum-verified. All 53 records passed provenance,
prefix, configuration, seed and timeout checks. Independent validation found
**two valid completions, three terminated invalid outputs, 39 final-output
timeouts and nine reasoning timeouts**; no runtime or context-limit failures.
The two valid completions needed 1,045 and 2,173 additional tokens, respectively.
All 46 previously likely-persistent cases timed out, and all 24 whitespace cases
added only whitespace. Full results and the local report are in
`experiments/results/20261113T180247Z__schema_continuations_full/analysis/`.
No further GPU allocation is needed for this experiment.
