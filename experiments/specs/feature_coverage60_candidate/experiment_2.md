# Experiment 2: approved feature-focused60 — ours versus XGrammar

Status: APPROVED by the user, 2026-11-30 Central. Priority is ours versus
XGrammar across four models, with one measurement per cache condition and no
repetitions. This study replaces the old targeted60 workload, sampled decoding
and 24B fourth model in sequential_mask_comparison/experiment_2.md.
Those historical experiments remain immutable. Prompt development stops at the
38-pass configuration; do not select prompts using new60 outcomes.

## Questions and interpretation

Measure schema-valid completion, source fidelity, joint success, latency and
resource costs; test whether reusable artifacts reduce request overhead.
A performance/reliability tradeoff is a valid outcome. Do not assume superiority.
This is a feature-targeted stress study, not population-wide schema coverage.

## Frozen workload

- tasks.json SHA256: 0b1a81ad582e311bfb432f8bc1215f811427fed7e026161891f0c5f6ac44b295.
- 60 distinct schemas and unchanged upstream extraction/create-by-description tasks:
  37 mdonigian,23 Benchson (20train/3test upstream labels).
- Strata:2 known XGrammar compilation rejections;28 admitted-invalid diagnostics;
  30shared-coverage controls. Diagnostics use pinned XGrammar0.2.8 and do not
  predict that the model will produce invalid documents on28tasks.
- Independently demonstrated feature gaps overlap:14conditional requirements,
  7scalar uniqueness,2closed-record uniqueness,8decimal multipleOf,
  1pattern/length intersection. Report each stratum and source separately.
- 26tasks overlap original60 development. No held-out or representative-sampling
  claim. Selection used feature diagnostics, not measured model wins or latency.
- Missing sourced feature families: dependentRequired,contains/minContains/
  maxContains,propertyNames,prefixItems,evaluated closures,active recursion.
  Do not claim this suite exercises the whole supported subset.
- All60 have Qwen8 native preparation preflight;59original reference instances
  reproduced, and one19-digit identifier has a reachable schema-permitted string
  representation. Preserve that reference and numeric-profile limitation explicitly.
- No task replacement after inspecting this study's model outputs. Any discovered
  input/scorer problem gets an audit note and versioned correction applied to all
  systems, with original results retained.

## Models and common execution

| Model | Weight precision | Pinned revision | Native context tokens |
|---|---|---|---:|
| Qwen/Qwen3-8B | BF16 | b968826d9c46dd6066d109eabc6255188de91218 |40960|
| Qwen/Qwen3-14B | BF16 |40c069824f4251a91eefaf281ebe4c544efd3e18|40960|
| mistralai/Mistral-7B-Instruct-v0.3 |BF16|c170c708c41dac9275d15a8fff4eca08d52bab71|32768|
| mistralai/Mistral-Nemo-Instruct-2407 |NF4, BF16 compute, double quantization|04d8a90549d23fc6bd7f642064003592df51e9b3|131072|

The fourth model is the user-approved smaller replacement, not the historical
Mistral-Small24B. Same model/precision/context applies to every system for that model.
Record actual runtime configuration; do not silently substitute a model/precision.

All generation: reasoningOFF, greedy (do_sample=false; no top-k/top-p filtering),
seed0, batch1, one active document per GPU. No retries, repair, or best-answer selection.
Qwen native thinking disabled; no reasoning turns for Mistral. Preserve exact
chat-template identity and fixed date metadata. Fresh KV for every document;
retain KV between our holes. No cross-document prefix caching. No source truncation.

Primary ours setting: semantic_questions, schema_context=omit, typed seed bundle
SHA256 5d7839d99f8a77970e2170d9f2a9fc8ffe78d097479d1f948343abc9a94b5030,
mask2. This is the unchanged seed that achieved38/60 reviewed semantics on original60,
not a GEPA-learned improvement and not evidence of a maximum achievable score.
Use this same template across models; model-specific prompt tuning is not primary.

XGrammar receives the same complete upstream task/source, full original
schema, and a fixed whole-document/direct-answer instruction. Ours receives the
same source and deterministic field questions with descriptions/restrictions/options,
without the raw schema. Interface differences are part of the proposed system.
Never expose references, rubric answers or source-review corrections to generation.

## Systems

| System | Fixed behavior |
|---|---|
| Ours | Compiled deterministic structure plus local constrained semantic holes; mask2 |
| XGrammar0.2.8 | any_order=false,strict_mode=false,max_threads=1; actual forced-token/jump-forward execution ON |

llguidance and unconstrained decoding are deferred; they are not part of the
approved primary matrix. Do not delay this comparison to run them.

Pin all packages, compiler/runtime source and container digest after RunPod smoke
checks. The current matched Transformers/resident harness is the execution layer;
this is not a measurement of SGLang server throughput or Strata. Forced-token
integration is CPU-tested; real GPU instrumentation must pass before the main run.
Preserve rejection rather than retrying with a permissive backend flag.

## Cache conditions and repetitions

Cold: schema-specific compilation/preparation cache empty; compile and link a fresh
artifact, create fresh request state, then generate. Shared model/tokenizer resources
remain resident and their one-time initialization is reported separately.

Resident: retain the immutable prepared artifact; create fresh mutable request state
and KV, then generate. Ours reuses PreparedSchema/native linked tables; XGrammar
reuses CompiledGrammar with a new matcher. Deferred/lazy backend work remains
charged to the request that performs it.

- 60tasks x4models x2systems x2cache conditions = 960 scheduled cells,
  or 240 per model. Rejections occupy cells but do not invoke the model.
- Exactly one measurement per cell. No repetitions, retries, repair or best-answer
  selection. Cold and resident executions are distinct cache conditions.
- Save both outputs; report any output difference between cache conditions.
  Do not treat the two conditions as independent semantic trials.
- Rotate/balance system and cache-condition order within each model. Cold artifacts
  must actually be fresh regardless of order; record cache hits and artifact hashes.
- Primary per-task timing is single-run latency, explicitly labeled as such.
  There is no per-cell variance estimate or timing confidence interval.

Disk diagnostics: time file read/deserialization, integrity/compatibility checks,
native table restoration, private runtime-plan materialization and fresh request
setup. Ours and XGrammar have disk artifacts. Measure these CPU paths separately
once per schema/system; report OS page-cache conditions. The current diagnostic
saves immediately before loading, so it is not a cold filesystem-cache measurement.
Test loaded/resident equivalence.
Do not label load-time-plus-resident-generation sums as measured disk end-to-end.
The primary GPU matrix has cold and resident conditions, not a third disk condition.

These60 have distinct schemas. Running each task in cold and resident conditions
demonstrates artifact reuse, not semantic generalization to different documents
under one schema. Amortization at N=1,5,10,100 is a labeled projection, not measured
traffic. This study does not estimate repetition-to-repetition timing variability.

## Limits and conformance contract

Schema evaluation: Draft2020-12, format annotation rather than assertion; strict
JSON parsing with duplicate-key rejection; independent validator with exact decimal
multipleOf checking. No lossy schema rewrite to accommodate a backend.

Use the existing production completion policy, including its effective per-schema
limits: max_value_bytes4096,max_items16,max_properties16,max_key_bytes128,
max_recursive_calls128,max_json_depth3; numeric profile16significant digits,
orders[-12,12]. The policy names include finite defaults: explicit schema bounds or
minima can supersede some defaults. They are not all universal hard ceilings.
Publish the actual lowered/certified limits for every schema/hole. No hole-count cap.
Compilation has no arbitrary elapsed-time or plan-size rejection threshold.

Generation has a common300-second ceiling per document, measured after generator
setup, across systems/cache conditions. Compilation/linking/loading/setup are timed
separately and not charged against that generation ceiling. No additional shared
answer-token cap; record all tokens. Our local completion allowances remain active.
Respect each model's native context; do not silently truncate/extend it.
A deadline is censored generation, not proof of an infinite loop. Keep partial output
and loop diagnostics. No automatic longer-budget retest; any useful-progress follow-up
requires a separately labeled cohort after review. Model/context/budget failures are
not compiler rejections. Finite constructive completion is conditional on the
supported profile; it is not a guarantee of success before a wall-clock deadline.

## Measurements and timer boundaries

Primary request latency excludes independent schema validation and semantic scoring.
Also publish validated latency separately. Model download/load is setup, not per-task.

- Cold request: before fresh schema preparation through final output/failure.
- Resident request: before fresh generator/matcher state creation through output/failure.
- Generation: ready request state, before any document prompt prefill, through output/failure.
- Components: schema parsing/compilation, certification, tokenizer linking, artifact
  save/load, runtime initialization, prefill, decode, native mask computation/application,
  forced-span proposal/prefill, deterministic runtime work and validation.
- Nested/overlapping timers are not added together as disjoint costs. CUDA completion
  is synchronized at request boundaries; record actual GPU-event measurements.
- Work: prompt tokens, sampled/generated tokens, deterministic/forced spans, calls,
  holes, context peaks, output bytes and finish reasons.
- Memory: preparation/compiler peak, schema-specific artifact resident memory,
  generator/request peak including native children, disk artifact bytes, shared
  tokenizer baseline, model baseline and incremental GPU peak. Report sampled RSS/PSS
  limitations; do not call process RSS delta exact object ownership or sum shared
  pages as unique bytes. No model-weight dominance in the artifact headline number.

For every selected token under masks, save removed mass, blocked argmax,
allowed-token count, EOS availability, selected ID and answer/hole position. With
greedy decoding use softmax(raw logits) at T=1 as the diagnostic distribution;
this is not the actual deterministic sampler distribution. Record syntax/value vs
completion-budget intervention where available, without inventing a decomposition.
Forced spans have no sampled logits: mass is N/A, never fabricated zero. Record
forced-span tokens/time separately. Save actual compressed masks or sufficient exact
backend/state data for explicitly labeled replay; removed mass must be captured live.

Report mean/median/p95/sum of removed mass and blocked-argmax fraction by task,
model and hole type. Sums are not failure probabilities. Different prompts/prefixes
prevent a matched-prefix causal interpretation. Mask instrumentation stays enabled
for the primary timing matrix; a separately labeled pilot calibration quantifies
its overhead without subtracting guessed costs from the main measurements.

## Independent scoring and presentation

Use implementation.feature_coverage60_scoring.score for this manifest, with identity
checks and source-grounded rubrics. Do not accidentally dispatch the old60 scorer
by alias-free task IDs. Freeze rubric hashes before the main run.

Schema outcome and semantics are independent. A schema-invalid JSON document may
be semantically correct. For semantic interpretation only, allow the same logged
single-fence extraction rule for every system; do not repair fields/values. Keep
strict whole-response schema/framing status unchanged. Ambiguous duplicate keys or
uninterpretable content are unassessable. Review paraphrases and source disagreements
blind to system using the same source policy; preserve automatic and reviewed labels.

Primary denominator: all60 tasks for each model/system/condition. Report schema-valid
completion, semantic pass and joint success, plus semantic fail/unresolved/unassessable.
Distinguish compiler rejection, preparation/profile failure, invalid JSON, schema
violation, runtime error, context exhaustion and generation deadline. Repetitive
output is a diagnostic attached to an outcome, not a substitute for the actual
finish reason. Interrupted reserved cells remain interrupted; resumption does not
automatically rerun them.

Show per-model outcome bars/error heatmaps, cold/resident request-time breakdown,
success-versus-time curves, paired-valid latency comparisons with denominator,
artifact memory/load/compile plots, token savings and mask-pressure traces.
Report all tasks plus each of the3prespecified strata. Do not interpret faster
failures as latency wins or extrapolate the selected suite to all JSON schemas.
The existing admitted-invalid probes remain a distinct conformance diagnostic annex,
not substituted for end-to-end model task results. No headline compiler-acceptance-only win.

## Platform, pilot and remaining gates

Final platform: RunPod, using four identical NVIDIA L40S GPUs arranged as two
pods with two GPUs each. One model worker per GPU; ours and XGrammar for that
model use the same GPU. Each worker sees exactly one assigned GPU. The quoted
rate is $1.09 per GPU-hour ($4.36/hour for four GPUs, plus applicable storage).
The maintained lifecycle guard remains enabled within the approved session.
Record actual pod/GPU identities and the container digest in the run artifacts.

The two workers on each pod share host CPU and memory resources. Record that
concurrency when interpreting compilation and setup latency; one measurement per
cell cannot characterize host-contention variance. Do not combine historical
TACC or other hardware timings with this cohort as if hardware were controlled.

Start with a real5-task Qwen8 integration/timing pilot on the same intended stack:
benchson_test-sp_18_Normalized,mdonigian-eval-276,mdonigian-eval-392,
mdonigian-eval-140,benchson_test-kb_899_Normalized. These cover rejection,
conditional enforcement, uniqueness/numeric constraints, shared small and larger
source contexts. The pilot has 20 scheduled cells: 5 tasks x 2 systems x 2 cache conditions.
Verify real forced spans, fresh document state, cached mask equivalence, scorer
routing, per-token mass, independent timing and memory on actual GPU execution.
If fixes change code/configuration, retain pilot separately and freeze a new main
cohort rather than mixing versions. Brief model-load/precision smoke checks are
also required for each model on the actual RunPod image, particularly Nemo NF4
and Mistral tokenizer dependencies. A passing CPU test is not a GPU pilot result.

Runner: implementation/feature60_experiment.py. It freezes the60-task manifest
and typed prompt bundle, uses feature_coverage60_scoring, enables actual XGrammar
forced decoding, rotates system/cache order, and records source/model/package/
container/rubric identities. Cold preparation is fresh even when resident runs first.
CPU schedule, cache, scoring, resume and native forced-decoding tests pass.

Remaining execution gates: real GPU forced-token/mass/timing checks; prepared-
artifact load/equivalence across tokenizers; per-model context/resource checks;
and verification of synced measurements. CPU evidence alone does not establish
that this final comparison has passed on RunPod.

Estimate full runtime from pilot component times and observed failures before
requesting the full walltime. No credible precise completion promise yet. At the
300s ceiling, generation alone has a loose worst case 80 GPU-hours (20 hours on
4 GPUs), plus preparation; this is not the expected runtime. Report the measured
pilot estimate and resource status before scaling the full run.
