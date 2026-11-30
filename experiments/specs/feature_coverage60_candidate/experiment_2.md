# Experiment 2: new feature-focused60 — configuration for user review

Status: PROPOSED, 2026-11-30 Central. No final-study GPU job is authorized or
launched by this document. If approved, this proposal replaces the old targeted60 workload,
sampled decoding and 24B fourth model in sequential_mask_comparison/experiment_2.md.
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

Baseline models receive the same complete upstream task/source, full original
schema, and a fixed whole-document/direct-answer instruction. Ours receives the
same source and deterministic field questions with descriptions/restrictions/options,
without the raw schema. Interface differences are part of the proposed system.
Never expose references, rubric answers or source-review corrections to generation.

## Systems

| System | Fixed behavior |
|---|---|
| Ours | Compiled deterministic structure plus local constrained semantic holes; mask2 |
| XGrammar0.2.8 | any_order=false,strict_mode=false,max_threads=1; actual forced-token/jump-forward execution ON |
| llguidance1.9.1 | lenient=false,coerce_one_of=false; actual forced-token execution ON where available |
| Unconstrained | Same model/source/schema, ordinary whole-document decoding; no schema mask |

Pin all packages, compiler/runtime source and container digest after TACC smoke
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
reuses CompiledGrammar with a new matcher; llguidance deep-copies a pristine prepared
matcher. Deferred/lazy backend work remains charged to the request that performs it.
Never count grammar-string storage alone as compiled llguidance reuse.

Unconstrained has no schema-artifact cache. Run it once per task/model/repetition,
not twice under artificial cold/warm labels; the same result may appear in both plots.

- Stage1: 60tasks x4models x(3constrained systems x2conditions +1unconstrained)
  =1680scheduled cells. Rejections occupy cells but do not invoke the model.
- Target3 timing repetitions:5040scheduled cells total. Finish one complete
  repetition first; size additional allocation from measured pilot data.
- Repetitions are timing measurements, not retries or independent semantic trials.
  Save every result, report any nondeterministic output differences; never take best-of3.
- Rotate/balance system and cache-condition order within each model. Cold artifacts
  must actually be fresh regardless of order; record cache hits and artifact hashes.
- Primary per-task timing is median of3 with range. With one completed repetition,
  explicitly label single-run latency; do not invent timing confidence intervals.

Disk diagnostics: time file read/deserialization, integrity/compatibility checks,
native table restoration, private runtime-plan materialization and fresh request
setup. Ours and XGrammar have disk artifacts; llguidance compiled-parser disk
serialization is unavailable in the pinned API. Measure these CPU paths separately
with repeats and report OS page-cache conditions. Test loaded/resident equivalence.
Do not label load-time-plus-resident-generation sums as measured disk end-to-end.
The primary GPU matrix has cold and resident conditions, not a third disk condition.

These60 have distinct schemas. Repeated identical tasks demonstrate artifact reuse
and timing variability, not semantic generalization to different documents under
one schema. Amortization at N=1,5,10,100 is a labeled projection, not measured traffic.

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
violation, runtime error, context exhaustion and generation deadline. Repetition is
a diagnostic attached to an outcome, not a substitute for the actual finish reason.

Show per-model outcome bars/error heatmaps, cold/resident request-time breakdown,
success-versus-time curves, paired-valid latency comparisons with denominator,
artifact memory/load/compile plots, token savings and mask-pressure traces.
Report all tasks plus each of the3prespecified strata. Do not interpret faster
failures as latency wins or extrapolate the selected suite to all JSON schemas.
The existing admitted-invalid probes remain a distinct conformance diagnostic annex,
not substituted for end-to-end model task results. No headline compiler-acceptance-only win.

## Platform, pilot and remaining gates

Final platform: TACC Vista. Proposed full scale is4identical GH GPUs, one model per
GPU, with all four systems for that model measured on its same GPU. One-node-per-GPU
regular gh partition is the intended layout, subject to allocation checks. No
submission in this critique turn; state requested nodes/partition/runtime before
submission. Queue delay is separate from experiment execution. Do not publish
cross-platform RunPod-vs-TACC latency comparisons.

Start with a real5-task Qwen8 integration/timing pilot on the same intended stack:
benchson_test-sp_18_Normalized,mdonigian-eval-276,mdonigian-eval-392,
mdonigian-eval-140,benchson_test-kb_899_Normalized. These cover rejection,
conditional enforcement, uniqueness/numeric constraints, shared small and larger
source contexts. One repetition gives35scheduled cells, including cache conditions.
Verify real forced spans, fresh document state, cached mask equivalence, scorer
routing, per-token mass, independent timing and memory on actual GPU execution.
If fixes change code/configuration, retain pilot separately and freeze a new main
cohort rather than mixing versions. Brief model-load/precision smoke checks are
also required for each model on Vista, particularly NF4 on ARM/GH.

Remaining implementation gates: final manifest/scorer adapter in comparison runner;
real GPU forced-token checks; fresh cold-cache/reset checks; prepared-artifact
load/equivalence across tokenizers; per-model context/resource preflight; recording
all source/model/package/container/rubric hashes. Existing CPU checks do not mean
this final four-system runner has already passed on Vista.

Estimate full runtime from pilot component times and observed failures before
requesting the full walltime. No credible precise completion promise yet. At the
300s ceiling, Stage1 generation alone has a loose worst case140GPU-hours (35hours
on4GPUs), plus preparation; this is not the expected runtime. Report the measured
estimate and queue status, then choose allocation duration accordingly.
