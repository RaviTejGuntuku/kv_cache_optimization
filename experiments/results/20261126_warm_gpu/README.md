# Warm-request GPU comparison — November 26

RTX 4090 pod `liz35xa7714j2u`, $0.89/hour, explicit two-hour session with lifecycle guard. Qwen3-4B pinned revision; serial Transformers loop, greedy, reasoning off, no outer document retries. JSONformer retains upstream internal numeric retries; these are recorded in each result. Our system uses no retries. All methods share the same GPU/model. Baselines receive explicit brevity instructions.

Limits: 8192 generated tokens/document; our holes 1024 tokens, document 32768 bytes, 128 holes. Context allowance 32768 tokens. Our deterministic structure is outside the generated-token count. Schema cache, native-domain cache and baseline matcher cache reuse are enabled. A request gets its own reset matcher state. JSONformer retains its native maximum array length of 10 and 256-token string/number limits; these are not identical to our 1024-token hole allowance.

## Completed pilot

Two unchanged tasks, six methods, two independent repetitions = 24 rows. Raw `pilot-8192.json`, independently validated table `pilot-summary.md`. All 12 task/method pairs returned identical results on repetition. Ours 4/4 valid; all other methods 4/4 valid except llguidance 2/4 (uniqueItems rejected on T08). JSONformer succeeding here does not establish enforcement of uniqueness.

Warm repetition latency (seconds):

| Task | Ours | Plain | XGrammar fixed | XGrammar any-order | llguidance | JSONformer |
|---|---:|---:|---:|---:|---:|---:|
| control-04 |0.717|0.666|0.648|0.629|0.953|1.502|
| T08 |9.846|9.006|9.154|9.067|rejected|36.026|

These are single warm repetitions, not statistical estimates. First-request timings include lazy work; model loading and shared primitive prewarming are excluded. The first XGrammar invocation additionally incurs substantial process-wide startup. Timing includes parsing, validation and scoring. Do not interpret this as production serving throughput.

## Validation and next stage

The Linux 562-case run reproduced the already-loaded timing-equivalence assertion from the old test file (561 passed). The corrected assertion excludes elapsed compilation time from deterministic-result equality; all 33 targeted Linux tests passed before the pilot. Both initial and rerun logs are retained. No generation semantics changed to resolve that test.

The final local regression passed all 562 tests (see `../20261126_warm_preparation/final-regression.log`). The latest local compiler adds string-domain reuse and singleton-type normalization after the GPU build was frozen; the raw GPU artifact hashes identify exactly what was measured.

The full run is 15 tasks × 6 methods × 3 repetitions, followed by our 15-task × 3-repetition local-prompt ablation. The full run completed all 270 measurements; both local-prompt ablations are complete. Full versus local prompting is an experimental context change, not a proven semantics-preserving optimization.

## Completed full comparison

All 90 task/method pairs have three measurements (270 rows). Independent validation against the original schemas gives:

| Method | Valid tasks / 15 | Failed tasks |
|---|---:|---|
| Ours |15|None|
| Plain |13|stress-35, stress-12|
| XGrammar fixed |15|None|
| XGrammar any-order |15|None|
| Strict llguidance |8|D13, stress-35, stress-12, stress-26, T05, T06, T08|
| JSONformer |6|D13, stress-35, stress-12, control-09, stress-26, T02, T05, T11, T18|

Every task/method returned identical results in all three repetitions. These repetitions measure latency, not independent semantic success samples. This configuration **ties XGrammar on observed validity**; it does not establish superiority over it. Earlier failure counts used different prompts and budgets and cannot be carried forward unchanged.

Strict llguidance rejects six tasks (unsupported oneOf, uniqueness or conditionals); D13 consumes all 8192 tokens without completing JSON. This is bounded noncompletion, not proof of infinite looping. JSONformer errors on nine tasks. Plain completes both failing cases but violates their schemas.

[Per-task first/repeated timings](full-summary.md) and [raw results](full-8192.json). First-request times include lazy setup but exclude model loading and shared primitive-mask prewarming. Times include validation/scoring. This is a serial Transformers harness, not production serving throughput.

## Prompt ablations and follow-up

The original local-prompt variant completed **14/15** tasks (45 measurements). On stress-35 the model chose 1124 items; the accumulated committed context redundantly stored leaves, their containing objects, and the complete array. The next prompt had 69,303 input tokens and failed the 32,768 context check. It did not return a schema-invalid success.

A lossless renderer fix removes a descendant only when exact pointer lookup in a retained complete ancestor proves the same JSON value and type. The reproduced prompt shrank to 10,810 tokens. No schema, array limit, token budget, or count instruction changed. The original failure is retained in `local-8192.json`; the corrected experiment is separately stored in `local-dedup-full-8192.json`.

A one-task GPU pilot passed, then the corrected variant completed **15/15** tasks in all three repetitions (45 measurements), with identical repeated results. The original frozen compiler/runtime binaries were retained; only the local prompt renderer changed, with its source hash recorded. The later CPU-only artifact-sharing compiler change is not included in these GPU measurements.

[Complete prompt ablation table](prompt-ablation.md) reports input/generated tokens, holes, output changes, valid counts, and warm times. Examples:

| Task | Full prompt warm s | Original local warm s | Deduplicated local warm s |
|---|---:|---:|---:|
| stress-35 |52.948|failed|4.774|
| stress-12 |59.153|62.015|41.730|
| stress-26 |2.763|4.757|2.701|

These prompt changes produce different documents and different amounts of learned/deterministic work. They are **not equivalent-output speedups**. The corrected stress-35 case still contains 1,124 items; the model's count is undesirable semantically even though the instance conforms. Several simpler tasks get slower. The full prompt remains the default; this experiment does not justify globally switching prompt interfaces.

The post-artifact-sharing local regression passed 565 tests, and the later prompt change passed 16 focused tests. The corpus-scale CloudFormation case remains unresolved due to final serialization memory pressure; it is not counted as accepted.

## Session closed

The maintained lifecycle tool verified zero post-sync differences for both the remote repository and `/workspace/schema-session`, then stopped pod `liz35xa7714j2u` at 2026-11-27 04:58:15 UTC. A follow-up status check reported `EXITED`. The lifecycle guard remains enabled for the retained stopped pod. The session ended within the approved two hours.
