# Autonomous JSON-generation optimization status

Updated2026-11-29. New goal contract: [GOAL.md](GOAL.md).
User correction: M-eval-287 and T20 MUST be rejected. Earlier all-eight acceptance entries below are historical and superseded.

## Local adversarial context sweep running — 2026-11-30 12:40 Central

Foreground session9588 runs60 frozen schemas serially for qwen8,qwen14,mistral7,
nemo12 using actual synced vocabularies and cached tokenizers, no model weights.
Current independent short-question backend, native masks2, original source and
production policy unchanged. Four context settings/task: below/exact certificate
bound (must refuse before native/filler), native window (admission-only), bound+1
(adversarial execution). Planned960 context records,240 adversarial executions.

Execution observation cap120seconds; incomplete is not a pass or certificate
failure. No compilation cutoff. Save per-task immutable outputs; one worker and
one torch thread to respect the8GiB laptop. Runtime source frozen for sweep.
Results:experiments/results/20261130_adversarial_context60/main. Pilot M253/M140
at30seconds correctly refused2boundary settings but observed-incomplete above
bound. Synthetic enum control with actualQwen vocabulary completed validly and
refused both undersized windows; this control is not a benchmark task. Two unit
tests passed. No whole-workload completion guarantee claim from these early tests.

## Pilot generating; Qwen full runs started — 2026-11-30

Remote integration45 tests passed (one skipped). Qwen8/14 each finished10pilot
cells:ours4valid,XGrammar4compiler rejections (int64 converter limit),plain2valid.
Verified local synced raw outputs, context certificates and mask measurements.
Full Qwen schedules now running; completed pilot cells skipped, no retries.
Mistral7/Nemo first ours cold cell hit300s observation deadline; retained as
incomplete. Resident pilot still running. Conditional continuation waits for all
10pilot cells, verifies instrumentation and refuses to scale on ours invalid
output or unexpected runtime errors; known wall-clock cutoffs remain reported.

Collector foreground tool session92505 syncs every60s through approved deadline.
Live page:/feature60-live-results. This empirical study is separate from the
universal legal-action adversarial completion audit now in progress.

## RunPod allocated; three-way pilot queued — 2026-11-30 12:02 Central

Pod gb71marpcwvgw7:4xA100-SXM4-80GB, secure pool, actual$8.76/hour total.
User approved the$2.19/GPU-hour increase. Four-hour deadline1796075947
(2026-11-30 15:59:07 Central); maintained guard remains enabled. Source upload
needed no-owner/no-group for shared-volume permissions; fixed maintained sync-up.
Targeted apt installation recovered bootstrap upgrade failure. Setup is active;
pilot launcher waits for compiler/runtime build and all pinned model downloads.
No evaluation rows yet. Source/config hashes recorded by runner; no retries.

Local results:experiments/results/20261130_short_context60_comparison, synced every
60seconds by bounded collector. Remote:/workspace/short-context60. Pilot runs
--through-task1 for all4models, retaining the full60 manifest; after inspecting
pilot results continue without that flag, skipping already completed cells.
Systems:ours,xgrammar_ordered,unconstrained;300cells/model,1200total.

## Provisioning retried — 2026-11-30 11:10 Central

On renewed user request, retried4xL40S secure,4xRTX PRO6000 Blackwell96GB
community ($6.76/hour listed total), and4xA100SXM80GB community ($5.56/hour
listed total). All creation requests returned HTTP400 capacity-unavailable despite
stock listings. Final maintained guard check confirms no pod. No billing or GPU
experiment started. Four-hour authorization and three-way1200-cell spec unchanged.

## Approved three-way retest; capacity blocked — 2026-11-30

User approved four matching L40S GPUs, up to$2/GPU-hour for four hours, and added
unconstrained decoding. Updated matrix:60 tasks x4 models x(ours cold/resident,
XGrammar cold/resident, unconstrained once) =1,200 evaluations. Dry-run confirms
300/model. No retries, reasoning off, same semantic and schema scoring.

RunPod rejected4-,2-,and1-L40S requests in both secure and community pools for
capacity. No instance was created and no billing started. User approved matching48GB+ substitutes at the same budget. RTX6000Ada
(secure/community), A40(secure), and A100SXM80GB(community,4/2GPU) creation
also failed for capacity. No pod created. Authorization remains available for
this session when matching capacity can be obtained. Existing lifecycle scheduler remains enabled. Latest completed
results remain unchanged; token-consumption graphs are being added separately.

## Four-model retest prepared — 2026-11-30

User requested XGrammar versus ours after prompt changes. Short independent
questions and AOT context admission now route through the existing feature60
cold/resident comparison, preserving the legacy default. New versioned manifest,
no retries, original frozen60 and four model/precision identities retained.
XGrammar remains ordered, one compilation thread, forced-token path enabled.

103 focused tests passed before one additional staged-resume test; all9 feature60
tests pass after adding it. Dry run schedules240 cells/model,960 total; all60
reference rubrics pass. Two-task staging preserves the full manifest and completed
cells, with no duplicate executions when continuing. This is CPU readiness only.
No model improvement claim or new GPU results. Latest guard check: no live pod.
GPU approval remains pending. Spec: experiments/specs/feature60_short_context_retest/README.md.

## Acceptance contract clarified — 2026-11-30

User explicitly accepts pre-generation context/configuration refusals. Once a
request is accepted, completion with a schema-valid document is required. Schema
compilation alone is not request admission. Track admission coverage and valid
completion among admitted requests separately; later context failures, dead ends,
and invalid outputs remain defects. This is the target contract, not a claim that
all current implementation paths have been verified. See GOAL.md and
STATIC_CONTEXT_ADMISSION.md. No runtime code or existing results changed here.

## Revised priorities — 2026-11-30

User accepts trailing XGrammar on semantic accuracy. Primary objective is
schema-valid successful completion; secondary objective is measured latency wins
on meaningful task classes. Semantics remain reported and reviewed, not the sole
optimization target. See GOAL.md. Further semantic-only template search is deprioritized.

- Existing feature60 evidence: Qwen8 and Qwen14 each complete60/60 valid, versus
  XGrammar49/60 and53/60. Across all four models ours completes228/240 valid;
  11Mistral7 context failures and oneNemo deadline still prevent an all-task claim.
- New CPU work:95 focused tests pass. Frozen12 context preflight admits90/144
  model/interface settings and refuses54 before generation. All12 schemas prepare.
  Independent prompts admit9/12 on each Qwen and Mistral7,12/12 onNemo.
- Three independent-mode refusals on the smaller windows arise from grouped answer
  allowances exceeding65K tokens, not just prompt verbosity. Admission prevents
  late context failure but does not solve successful completion for those settings.
- Next work prioritizes remaining completion failures and validates the new context
  contract, then measures matched timing. Keep semantic scoring as a regression
  check. No new GPU run has started; CPU preflight is not model-based validation.

## Static context admission and short questions — 2026-11-30

On new branch `codex/static-context-short-prompts`; not merged or model-validated.
Root implements task/tokenizer-specific AOT context admission; disjoint agents
implemented compact prompts and cost-plan lowering. Existing raw GPU results and
scorers remain unchanged. No new GPU session started.

- Cost IR adds sequential work, maximizes alternatives, and multiplies bounded
  repetitions; shared static-ref DAGs are not expanded into execution paths.
- Independent mode keeps initial context plus the current question, with bounded
  handled/reserved names for stateful object-building questions. Sequential mode
  preserves exact sampled history. No local mask or schema constraint weakened.
- Refusal at `required >= context_limit` precedes native/model generation and is
  classified as execution-configuration rejection, not schema rejection/timeout.
- Native adversary follows four nested long branches and resists completion;
  output validates and every call fits the reserved context. Byte-reference and
  four cached Qwen/Mistral tokenizer profiles checked. Legacy paths retained.
- M255 CPU admission with its original completion profile: independent bounds
  Qwen8/14 10,901; Mistral7 10,932; Nemo 6,100 tokens. Sequential worst-case refusal
  reflects its allowed nested additional fields, not expected model output size.
- Separate compact renderer replay of186 actual M255 questions: question-body
  tokens fall24.8% onMistral7 and25.7% onQwen8, with acknowledgments preserved.
  This is not new evidence of semantic improvement.
- Initial focused regression run:74/74 tests pass (expanded to95 above). Runtime integration committed
  as454fe341c; branch remains unmerged pending model-based semantic validation.

G3 has new CPU evidence; full optimization goal remains open. Next gate is
model-based completion and semantic-regression checks before merging. New billed
session requires permission; previous study GPUs remain stopped. Details and
reproduction: [STATIC_CONTEXT_ADMISSION.md](STATIC_CONTEXT_ADMISSION.md).

## Feature60 generation complete — 2026-11-30 08:20 Central

All960/960main evaluations completed and synced. Cold/resident correctness agrees.
Schema-valid per60: ours/QG8=60 vsXG49; Qwen14=60 vs53;
Mistral7=49 vs51; Nemo12NF4=59 vs52. Automaticsemanticpassesrespectively
26vs21,33vs23,14vs25,8vs21. These are not source-reviewedfinalsemantic scores.
Ours emitted no schema-invalid successfuldocuments:11Mistral7contextfailures and
1Nemodeadline remain. XGper240model-taskpairs:8compilerrejections,13deadlines,
12schema-invalid and2invalidJSON,205valid. Ours228valid/240.

Separate CPUdiskchecks failed ARTIFACT_CHECKSUM_MISMATCH whileloading the second
savedoursbundle onbothhosts. Cold/in-memory GPUstudy iscomplete and immutable;
diskloadreuse remains unvalidated. Preserve disklogs/bundles, investigate locally;
no generation reruns or changes to the frozen study. Bothpods stopped throughmaintainedtooling after zero-diff verified sync.
Collectorstopped; four GPUsno longerdoingbillablecompute. Lifecycleguardsremain
enabled forstoppedstoragecleanup. Localchecksumroot-causeauditassigned; noGPUrerun.
Resultswebsite /feature60-results holdscomplete data, timing pairs and rawtraces.

## Feature60 live status — 2026-11-30 08:04 Central

Latest synced main study:876/960evaluations (91.25%); pilots excluded.
Qwen8 andMistral7 complete240/240each. Qwen14 213/240; Nemo183/240.
Same counts in cold/resident for both completed models:
- Qwen8: ours60/60schema-valid versusXGrammar49/60. Automaticsemanticpasses26
  versus21; unresolvedscoring7versus10. No source-review overlayyet.
- Mistral7: ours49/60valid,11context_exhaustion; XGrammar51/60valid.
  Automaticsemanticpasses14versus25. Contextfailure exampleB899 accumulated167
  calls and32,765prompttokens at the32,768modelwindow. No input truncation/retry.
- Qwen14 currentlyours53validcached versusXGrammar47/53; incomplete.
- Nemo currentlyours45/46validcached versusXGrammar40/46; incomplete.
BothremainingGPUworkersarealive; deadlinecasescontinue to consume300seconds.
Currentprojection20–40minutes forremaininggeneration, plusCPUdiskchecks.
Collector/siteupdatesremainactive. Guarddeadline10:06Central; no scopeextension.
No changes to frozen prompts, masks, scorer, or model settings duringmeasurement.

## Current RunPod comparison — 2026-11-30 06:29 Central

User approved four GPUs, then prioritized ours versus XGrammar only and no
repetitions. Frozen60 ×4models ×2systems ×cold/resident =960 evaluations.
Reasoningoff, greedy, mask2, typedseed hidden schema, no retries; orderedXGrammar
has actual forced-token decoding enabled. Initial five-task pilot remains separate.

Two live pods, each2×L40S48GB: tj4utje7mook6m and877htdxgwo1ou1, $2.18/h each
($4.36/h total plus storage). Four-hour guards enabled, deadlines16:06:33UTC and
16:06:46UTC. Source60a08e490; raw destinationexperiments/results/20261130_feature60_comparison.
Allfourmodels nowrunningmain60. Qwen8five-taskpilot completed20cells:
18schema-valid,2expectedXGrammarcompilerrejections, no measured infrastructure
failures. Eachothermodel completedone-real-taskGPUcheck beforemainlaunch. Mainmatrixstilloneexecution
percachecondition; diagnosticpilots remainseparate frommainmeasurements.
32 CPU regression checks pass. Validation memory separated from generator memory;
initial prompt construction charged to generation consistently. GPU artifact checks passed18completedrecords,348actualXGrammarforcedtokens,
exactmaskbitset/selected-tokenchecks, cold/residentrecords, andvalidationexclusion.
Resultswebsitehttp://127.0.0.1:8771/feature60-results nowserves syncedrawrecords.

The snapshots below are historical and superseded where they conflict with this
current scope. The user accepts38/60 old-suite reviewed semantic passes as the
prompt-freeze point; new60 must not be used for further prompt selection.

## User steering: freeze prompts and review new60 protocol — 2026-11-30

User accepts38/60 as a practical stopping point and redirects priority to new60.
Freeze the typed-seed hidden semantic questions, greedy/reasoningoff/mask2;
no further prompt selection using new60 results. This is not a maximum-quality claim.
Original60 complete:58schema-valid,2expectedrejects,38reviewedsemanticpass,
19fail,1unresolved; fixed12subset9pass/3fail. Automatic scores retained separately.
Trace recovery completed64evaluations/10reflections; retainedseed .75 validation,
no demonstratedGEPA improvement. Prior interrupted51-output tracecohort retained.

New experimental configuration is proposed for critique, not launched:
experiments/specs/feature_coverage60_candidate/experiment_2.md.60external tasks,
4models/4systems, cold+resident constrained modes, unconstrained once;1680cells
per repetition, target3timing repetitions, finalplatformTACC. Driver/scorer routing,
actualGPU forced-span checks and platform smoke tests remain gates.

Existing authorized RunPod development: Qwen14 visible/hidden screens completed;
Mistral7 screen stopped before generation because sentencepiece/protobuf tokenizer
support is missing. The queued screen chain halted; this is infrastructure failure,
not a model semantic result. Original60 empty-bundle control already running on
GPU0 remains separate; no results-based prompt switch for new60. Guard remainson.

## Live RunPod GEPA session

User approved two L40S GPUs, $2.18/hour total plus storage, guard deadline
2026-11-30 03:11:57 Central. Pod gdp9hj3ilgedsu; guard enabled. TACC job1180916
was cancelled while pending. No TACC model evaluations ran.

- Real GEPA pilot complete:8 metric evaluations,2 reflections; seed retained.
- First full searches complete: hidden116 / visible114 document evaluations;
  all230 schema-valid. Selected validation scores3/4 and2/4 respectively; neither
  improved over its seed. Do not present repeated optimizer tasks as230 unique tasks.
- Nemo NF4 hidden empty-bundle control:12/12 schema-valid, automatic3/12 semantic
  passes, exact-output source review4/12. Not a matched baseline comparison.
- One bounded trace-feedback follow-up search running (hidden, budget120,
  minibatch3), with actual failed questions/answers and source excerpts in reflection
  only. It does not alter source/masks/scorers during generation.
- Original60 hidden typed-seed confirmation running in parallel. Followed by
  fixed12 visible/hidden screens on Qwen14, Mistral7, NemoNF4 and Qwen8 visible.
  Qwen8 hidden12 is a subset of original60; no duplicate screen needed.
- Frozen follow-up source9c7219c0a. Generation greedy, reasoning off, mask2,
  no document retries. Raw data under experiments/results/20261130_prompt_gepa;
  website http://127.0.0.1:8771/gepa-results. Update from synced artifacts only.
- Concrete audit: M219 prematurely tries closing a minLength10 string, then
  enters repeated think-tag text under masking; M283 wrong category has zero
  blocked argmax. Different mechanisms; neither supports a blanket model-blame claim.

Gates remain3/7 for the broader goal. Final frozen four-system/cache comparison
remains on TACC. See GEPA_SEARCH_REVIEW.md and the frozen follow-up plan in
experiments/specs/prompt_optimization_tacc/runpod_followup_plan.md.

## Platform steering: RunPod development, TACC final comparison

User selected RunPod for prompt optimization/follow-up tests. TACC job1180916
cancelled while pending; no GPU evaluations ran. Original pilot source and split
remain frozen. No current RunPod pod was found for the previous session name.
Two matching >=48GB GPUs, <=$2/hour each, up to4hours proposed; specific billed
session approval required before provisioning. GEPA is implemented and CPU-tested,
not yet model-tested. Final frozen four-system/four-model evaluation stays onTACC.
Actual forced-token baseline loop and new60scorer now CPU-tested; root integration
and GPU checks remain gates, not claimed measured wins.

## TACC GEPA pilot — current

User directly authorized real automatic prompt optimization, multi-model12 and
original60 confirmation, then frozen four-system cache-on/off comparison. TACC
replaces RunPod for this work; no new RunPod session.

- Implemented pinned GEPA0.1.4 with actual reflection/evaluator integration,
  deterministic frozen template bundles and unchanged schema enforcement.
- CPU integration uses the real GEPA search with fake model feedback; it is not
  a semantic improvement result. Renderer/native/driver regression checks pass.
- Frozen pilot source97a836f89d1b0939f077b15ea254d1f68007c959 transferred.
- TACC job1180916: one gh-dev node, one hour, accountCCR26042. Latest observed
  statePENDING(Priority). Lowercase account submission rejected before job creation;
  standard allocation checker identified uppercase project spelling, which passed.
- Run20261130T045200Z__prompt_optimization_tacc_pilot; Qwen3-8B BF16,
  reasoningoff, hidden schema, greedy, mask2, no document retries. GEPA pilot
  budget12 metric evaluations,4validationcases,35trainingcases; fixed12screen
  excluded from training. Pilot optimizes globalinstruction first.
- No new GPU results or GEPA semantic gains yet. Original60 best36/60 reviewed;
  frozen12 screen best9/12 reviewed with all12schema-valid.
- New feature-focused60:2XGrammar rejections,28enforcement counterexamples,
  30sharedcontrols; allCPUprepared, scorerintegrationpending, noGPUclaims.
- Context headroom now logged; no source truncation, no claim of fullholecontext
  reservation. Final comparison still gated on real baseline jump-forward wiring,
  source-reviewed scoring and NemoNF4Vista compatibility.

See experiments/specs/prompt_optimization_tacc/EXPERIMENT.md for the design.
The older activity snapshots below are historical, not current resource status.

## Active prompt-mode comparison — 2026-11-29 evening

Direct user authorization: two matching L40S GPUs, $1.09/hour each, one hour maximum, guard enabled. Pod `gh66cuy4i0s98p`; hard deadline2026-11-30 04:22:20UTC. Automatic optimization goal remains paused.

- Frozen source `cceadac867f2052a83b1ec654d6e7183a9d47ca2`; matrix in `experiments/specs/prompt_modes/20261129_matrix.json`.
- Twelve development tasks × eight modes =96 documents: interface × schema visibility × greedy/sampled. Qwen3-8B, reasoning off, full local masks, per-token mass, no retries. No fresh baseline generation.
- All12 CPU compile/certify/prepare/start in both interfaces;44 combined regressions pass. CPU checks are not a global proof of implementation correctness.
- Raw results sync locally under `experiments/results/20261129_prompt_modes`; report at http://127.0.0.1:8771/prompt-mode-results . Separate observed and common-completed comparisons.
- Prefix/include/greedy S03 shows unintended property-name generation followed by repeated whitespace. Preserve this measured failure; no mid-cohort fixes.
- Once all96screen cells complete, remaining approved time may evaluate selectedmode on remaining48original60tasks under the preregistered ranking. The12-task screen does not replace full60confirmation.

## Current stage

Gates **3/7 verified** under the broader goal. The automatic optimization goal remains paused; current work follows direct user requests. The original60 semantic-question GPU run is complete and synced. Its RunPod session has stopped. The separately approved scalar-map follow-up is also complete and its GPU has stopped after verified sync.

- **Schema priority:** successful documents must satisfy the original supported schema. Semantic optimization must not weaken this contract; failures/rejections stay explicit.
- **Measured:** Qwen3-8B, reasoning off, original60, ours only, no document retries. 58 schema-valid documents, M-eval-287/T20 expected rejects, zero runtime failures/deadlines.
- **Source-reviewed semantics:** current36 pass/22 fail/2 unavailable; historical ours26/26/8, XGrammar44/12/4, llguidance22/9/29, plain48/12/0. Historical timings are not paired comparisons. Source review modifies scores only, applies exact-output decisions symmetrically, and preserves raw/automatic scores.
- **Latest measured candidate:** scalar maps plus expanded union metadata produced58 schema-valid documents,2 intended rejects,0 runtime failures,35 semantic passes/23 failures. Previous semantic-question version has36 passes. Dictionary fact checks improve, but T17 regresses; this is not an overall semantic win. See [scalar-map results](SEMANTIC_MAPS_RESULTS.md).
- **CPU-only next repair:** restore descriptions lost through ancestor static references; masks unchanged. Exact-Qwen saved-trace context audit passes after concise annotation recovery; no model result yet.
- **Residual:** optional omissions, category-selection mistakes, field-name/output-frame confusion, and count-first complex arrays. Do not assume each is caused by masking, or promise perfect semantic extraction. Investigate evidenced interface defects, then report residual errors and inter-model variation.

| Gate | State |
|---|---|
| G0 main committed/pushed/verified | Complete:4e3035caa pushed to origin/main; new semantic work is on codex/semantic-question-lowering |
| G1 complete root-cause audit | Complete; follow-up source and prompt-chain audits now available |
| G2 six accepted / two rejected | Complete; actual original60 run also emits58 valid documents and the two required rejections |
| G3 semantic interface | Integrated and model-tested; scalar-map follow-up CPU-tested, semantic gap remains |
| G4 new60 extraction feature coverage | Provisional external60; rubrics/coverage checks pending; old60 preserved |
| G5 measured semantic optimization | Improvement on original60 with regressions retained; not complete and no fresh optimized-baseline comparison yet |
| G6 reproducible delivery/site/resources | Cohort source, raw results, review profiles and website preserved; broader delivery incomplete |

Details: [completed run](SEMANTIC_QUESTIONS_RESULTS.md), [source audit](SEMANTIC_QUESTIONS_SOURCE_REVIEW.md), [failure analysis](SEMANTIC_QUESTIONS_FAILURE_ANALYSIS.md), [interface](SEMANTIC_QUESTIONS.md).

## Frozen baseline evidence

experiments/results/20261129_targeted60_l40s, Qwen3-8B reasoning off,
three timing repetitions, four L40S workers, no document retries.
Schema-valid counts out of60: ours52, XGrammar54, llguidance31, plain57.
Development-audited semantic pass/fail/unscored: ours25/27/8, XGrammar43/13/4,
llguidance22/9/29, plain47/13/0. Not blind held-out scores.
XGrammar jump-forward was NOT enabled; KV retained within documents only.

Evidence links:
- experiments/analysis/notes/targeted60_semantic_root_causes.md
- experiments/specs/targeted_semantic60/tasks.json and manual_review.json
- experiments/results/20261129_xgrammar_feature_gap_cpu/results.json

## Recent implementation checkpoints (not full-system completion)

- b06df71f0 numeric spelling: 33 relevant tests plus OCaml tests passed.
- 4f54cce7f explicit extraction capacity/disk round trip:10tests passed.
- caec2faea same-controller nested trees:9tests and OCaml tests passed on small
  profile; M293 production profile failed after188seconds, cause unconfirmed.
- 27a6db4e5 append-only stream buffer:4tests, actual cached Qwen3-8B tokenizer
  round trip succeeded with one chat turn. Not yet integrated into live generation.
- af065f5df forced-token adapters:7tests passed; serving-loop integration pending.
- edf37694e native prefix checkpoint: C++ build passes; opt-in path is unfinished
  and must be reviewed/tested before use. This is preservation of interrupted work.

## Next actions

1. Keep both completed60-task cohorts and the instrumentation pilot separate; website shows exact source-reviewed judgments and original diagnostics.
2. Review and CPU-test the reference-metadata repair; isolate any further GPU experiment and request a new billed-session approval. Do not rerun baselines prematurely.
3. Stop speculative prompt churn: choose further changes only from actual traces and controlled tests. Cross-model results, especially Mistral-7B, test the proposed model-size dependence rather than assume it.
4. Finish the independently sourced feature-covering workload and optimized-baseline evaluation when the semantic interface stabilizes.

## Historical iteration log (earlier scope; superseded where it conflicts)


### Cycle0 — workflow setup
- Created discoverable/versioned skill and active goal; no GPU launched.
- Confirmed baseline evidence and prioritized failures; gates deliberately remain0/7.
- Independent workflow review tightened Gate5: a worse semantic pilot cannot be called finished by documenting limitations.
- Numeric-spelling implementation agent active, restricted to numeric compiler code/tests; parent owns integration and ledger.
- Next: numeric regression fix; string boundaries; stream integration and baseline forced-token APIs.

### Cycle1 — numeric completion and extraction capacity
- Committed numeric trailing-zero fix `b06df71f0`: ordinary numeric masks accept
  equivalent spellings including `1.050`; canonical uniqueness domains unchanged.
  Evidence: 33 numeric/collection/conditional Python tests and OCaml dune runtest pass.
- Targeted60 protocol v2 now records an explicit completion policy, defaulting to
  4096 wire bytes for unbounded strings; library defaults and old results unchanged.
  Regression proves a long source string is reachable through freshly prepared
  and disk-loaded native masks, and blocked under the former256-byte allowance.
  Ten tests pass: test_extraction_capacity and test_targeted60_experiment.
  This increases declared capacity; it does not guarantee arbitrary source lengths.
- Same-controller nested-conditional implementation is under CPU verification.
  Original benchmark compilation is being allowed to finish without an artificial
  rejection timeout; expensive numeric lowering may require profiling.
- Gates remain0/7: continuous-prefix stream and real-model evidence are still pending.
  No GPU launched. Next: runtime prefix handoff and optimized baseline integration.

## Publication checkpoint

2026-11-29: source and specifications published as4e3035caa on main, with
origin/main ancestry retained (no force push). The prior1217+local commits and
raw large artifacts remain on codex/pre-publication-history-20261129. This
snapshot avoids oversized blobs in unpublished history; it does not delete local
measurement files. Full history commit6a16e96a974015efe3318e8dc4e058693a12f527.
Temporary collision backups remain /tmp/kv-optimization-sync-backup; all29
colliding raw files matched the merged versions byte-for-byte. README preserved.

## Experiment staging correction — 2026-11-29

User requires initial GPU pilots to run ours ONLY, using existing old-ours and
baseline correctness on matched tasks to assess improvement. Fresh primary
comparison follows demonstrated improvement: ours versus XGrammar with
jump-forward enabled and any_order=False. No initial baseline reruns; historical
timings remain labeled historical. New60 tasks without matching old outputs need
fresh baseline measurements later, not borrowed scores. Full metrics retained.

## CPU implementation progress — 2026-11-29

- c356d4693: prefix-mode string responses use json_value_text and retain original
  JSON spelling (including Unicode escapes); final json_text preserves full wire.
  Legacy mode unchanged. Native runtime-prefix + stream-buffer + sequential tests:
  33passed. This is not yet full model-stream integration.
- a0265af72: exact numeric residue quotient removes redundant intermediate states
  without dropping trailing-zero spellings;34numeric tests and OCaml tests pass.
- 9827dcd02 and ed7bb0bcd: positive presence groups and exact string
  literal/complement partitions, existing runtime instructions.
- 06ff548fd: canonical ordinary arrays/tuples inside unique records; whole-value
  equality retained, no unique-tag shortcut. Count-policy propagation audit ongoing.
- Production numeric-profile compilation succeeded for original M293/M274/M283/
  M253/M272/T20 at8192outputbytes,16digits,orders[-12,12]. Six checks0.31–0.67s;
  compiler SHA256964694d8593ed6362594d1f661dae1e2be2f355daeca4046e610adc01d3804bf
  unchanged before/after run. Raw evidence:
  experiments/results/pilot_20261129_optimization_support/. No timeout applied.
- M284/M287 exact local predicate/presence normalization implementation active.
  No GPU run; semantic improvement not yet measured.

## Eight-case compilation and policy provenance — 2026-11-29

- eef1f513f supplies exact M284/M287 local predicate/presence constructors.
  22focusedtests pass including75original-schema truth-table/edge fixtures.
  Productionprofile compilation: M2840.242s, M2870.706s; no runtime/model claim.
- Canonical nested-array metadata now records contains_array from typed plans.
  Certification requires matching compiler-bound count defaults before accepting
  such opaque domains; missing/mismatched provenance requests recompilation.
  Legacy scalar-record domains remain compatible.18policy/certificate tests pass.
- Count-policy audit corrects earlier warning: strict production preparation DOES
  embed default array counts before DFA construction. max_items is a default for
  otherwise-unbounded arrays, not an unconditional hardcap; schema assertions
  still govern explicit maxima/minima. See canonical_array_limits.md.
- Next: all8 production prepare/link/save/load/CPU reference generation; native
  stream frontier implementation with exact byte-token seams; source-grounded new60
  inventory. Ours-only GPU pilot remains gated on CPU integration.

## Continuous model-stream CPU checkpoint — 2026-11-29

- f6b282256 adds PreparedSchema.generate_stream, using native byte-frontier masks
  and the serving Session.prefix/forward path. Source prompt appears once; exact
  sampled token IDs and injected deterministic bytes are retained. Per-token removed
  mass and blocked argmax are recorded; forced spans have no fabricated probability.
- Combined stream adapter/runtime-prefix/buffer checks:27 passed. After avoiding
  unnecessary model prefill for fully deterministic documents, all6 adapter tests
  passed again. Includes cross-field tokens, partial UTF-8, optional fields, variable
  list length, and prepared/disk-loaded entry points. Scripted logits, not a model
  semantic-quality result. Frontier tokenizer tables are not yet persisted/reused;
  adapter reports that limitation explicitly and claims no completion certificate.
- Full Qwen vocabulary width151936: all8 original rejection targets compile, link
  and generate their reference through strict CPU token steering.7/8 complete disk
  roundtrip. T20 export exits with SIGKILL after observed native footprint13.9GiB;
  export materialization is being replaced by streamed persistence. OS attribution
  is plausible, not proven. No schema-size rejection or compiler timeout introduced.
- New60 candidate committed78dfcd39d:40 Benchson,12 mdonigian,4 business emails,
  4 source-grounded QA controls. Original inputs and references retained; distinct
  new schemas. Not frozen: rubrics, acceptance and feature activation checks pending.
  Dependency/matching-count extraction sourcing gaps remain explicitly unresolved.
- Gates remain2/7. No GPU session launched; semantic improvement remains unmeasured.

## Measured stream experiment path — 2026-11-29

- 8bb99d700 integrates explicit json_stream selection in resident evaluation while
  preserving legacy question-mode defaults. Native frontier/vocabulary setup precedes
  generator_ready; prompt construction follows it. generation_done precedes independent
  validation. Sampled/inserted token counts, per-token mask mass, and artifact-reuse
  limitations are separate fields.11 focused adapter/timing tests pass.
- This is harness integration, not a measured accuracy gain or a completed cached
  frontier. Remaining prerequisites include all collection operators, completion
  certification, durable linked frontier data, and interrupted-stream trace handling.
- Artifact export work: lossless table RLE passes14 focused tests, but the M272
  bundle only shrank101.1MB to94.1MB. This does not establish memory safety for T20;
  further serialization work is required before rerunning its expensive export.
- No GPU session launched. Gates remain2/7; semantic validity remains the historical
  result until model experiments run.

## User corrections and priorities — 2026-11-29

- M-eval-287 and T20 must be rejected by general algorithmic support rules; six
  other original rejection cases remain acceptance targets. Independently
  constructible decision trees allow nesting but exclude controller/presence
  coupling and overlapping/exclusion/property-count-coupled presence groups.
- SGLang migration and requested Strata kernel investigation are secondary to
  feature support, semantic validity on old60, and the new feature-focused workload.
  Current serving is direct Transformers, not SGLang. An old limited SGLang hook
  exists; it is not the current stream integration. No migration claim is made.
- Native stream audit of previously prepared old60 artifacts:33 accepted,19 setup
  failures,8 unavailable artifacts. Failures exposed a string-domain preload bug:
  whole-document byte allowance was used instead of local completion byte allowance.
  Fix and separate-cohort rerun in progress; these are implementation errors, not
  intended schema rejections. Raw audit retained.

## Semantic pilot preparation — 2026-11-29

- Added ours-only optimization_pilot entrypoint and SEMANTIC_PILOT.md:12 fixed
  old60 diagnostic tasks, reasoning off, original model/sampling, mask2, no retries.
  All12 reference preflight checks pass;3 scheduling tests verify reservations,
  interruption preservation and zero baseline inference. GPU has not started.
- Corrected native stream audit after58b409ecc:52/52 prior artifacts accept saved
  documents;51/52 references reachable. B-o60293 alone hits its historical256-byte
  local allowance; the new pilot declares4096. Eight prior artifacts are absent.
  This is CPU reachability evidence, not semantic accuracy or completion proof.
- Compiler scope fix236e2c273:34 tests pass, including original8 production
  compilation yielding six accepts and explicit M-eval-287/T20 rejections.
  Current-code six-case artifact roundtrip verification remains in progress.

## Pilot trace and prompt checks — 2026-11-29

- 4c9692111: stream checkpoints every128 sampled tokens and at call end preserve
  detached token/mask snapshots and exact partial bytes. Checkpoint overhead is
  recorded.11 stream/scheduling tests pass; no hidden retries.
- 625576df0: avoid adding an identical schema when upstream task text already
  contains it; source text is retained verbatim. This affects9/12 selected pilot
  tasks.13 prompt/stream tests pass. Boolean-schema words in prose do not count
  as embedded schema documents. No semantic accuracy claim before model testing.
- Qwen vocabulary has all256 byte fallbacks. Nonempty content tokens consume at
  least one byte, so a byte-feasible suffix is representable. This does NOT imply
  completion within an arbitrary smaller context/token/time budget; such outcomes
  remain explicit operational failures. Native mask cost profiling is ongoing.

## Corrected support gate verified — 2026-11-29

G2 complete under the explicit six-accept/two-reject contract. All six result.json
records in pilot_20261129_optimization_preparation/corrected_scope/qwen_full/
report resident AND disk schema_valid/reference_equal. Two expected rejections
occur before tokenizer linking. Gates3/7; model semantic optimization is pending.
Specific GPU platform/session question submitted; no allocation/pod started.

## Original60 primary evaluation restored — 2026-11-29

User explicitly requires the same original60 workload where semantics were poor.
The runner now defaults to all60 including M-eval-287/T20 expected rejections.
The12 diagnostic IDs remain optional tags/subset, not the primary cohort. Initial
smoke cells belong to that same immutable run and are not rerun. Approved RunPod
session remains oneGPU>=24GB, <=$2/hour, <=2hours; preserve partial60 results and
request extension before additional billed time. No GPU created yet.

## Approved original60 RunPod session — 2026-11-29

User approved oneGPU>=24GB, <=$2/hour, <=2hours. Provisioned e647g8ch1gx0uo,
NVIDIA L40S48GB, actual$1.09/hour plusstorage. Started2026-11-29T23:23:19Z;
SESSION_STOP_AT1796001799 (2026-11-30T01:23:19Z). Lifecycle launchd active,
5-minute checks; no safeguarddisabled. NootherGPUstarted.

Full original60 is queued after setup. Source revision7267a41bed2361d1695454ae1f3c7b14843e5b29,
reasoningoff, ours/json_stream, max_value_bytes4096, 300s/document, noretries.
Remote root/root/kv_cache_research; rawresults experiments/results/20261129_original60_json_stream.
Launcher PID7395, setup PID7396 at first verified check. Session22467creationdone;
SSH launch handle64494 remains attached to live remote launcher, not a retry signal.
Modeldownloadcompleted; toolchainbuilding; 0/60generation results at lastcheck.
Local result directory receives rsync snapshots before analysis. Furtherbilledtime
requires approval; existing cells remainimmutable and incomplete reservationsarenotrerun.

## Original60 live semantic feedback — 2026-11-29 23:38 UTC

Gates remain3/7. Remote PID23420 confirmed live; guard reports active processes,
L40S $1.09/hour, session deadline01:23:19UTC unchanged. Frozen source7267a41bed.
Synced raw results before local report generation:24/60 observed,36pending.
23schema-valid documents,1intended T20 rejection; semantics11pass/10fail/2review/
1unavailable. On these same24 tasks, historical XGrammar and plain each have24
semantic passes; these are diagnostic controls, not matched timing results.
Compared with oldours:3repaired failures (M179/M418/M176),7regressions,8stable
passes,2persistent failures,4not-comparable/review outcomes. No improvement claim.

Concrete next-cohort fixes: allow legal whitespace at token/lexeme boundaries and
avoid forcing partial nonconstant scalar lexemes. M434 blocked space+quote before
selecting null; M140 forced INSP- changes token conditioning. Current remote source
and results stay immutable; local fixes require CPU regressions then separate run.
Broader baseline-control audit assigned separately; new60 source-rubric work continues.
Live website: /optimization-original60; prompts/output/masks and historical controls.

## Boundary repair and controlled prompting — 2026-11-29 23:45 UTC

Native correction48f029b4f + adapter regressions0abf4149d:38/38tests pass.
Broad frozen-artifact audit752cd3047:52/52saved outputs and51/52references
reachable, identical to previous cohort (one historical byte-limit mismatch).
No schema-language reachability regression observed. Current GPU cohort remains
frozen and live (PID23420 verified at15m18s); M287/T20 both reject as intended.
Separate boundary-only source4901795966bc60d9a919d157d7822f394d550bab archived
and uploaded to /tmp, not deployed. Wait for current run to finish before building
or changing GPU code. Prompt ablation follows separately, per SEMANTIC_PILOT.md;
default prompt stays unchanged for boundary comparison.

Source review9b16c5d7e accepts M076/M319 exact outputs with explicit agent audit
provenance; raw automatic scores remain visible. Latest report39completed:
38schema-valid,1rejection;18semanticpass/20fail/1unavailable. Partial subset only.
New feature-suite review progressing (27/60); unsupported source-reference claims
are marked for replacement, not made into invented rubric assumptions.
Gates remain3/7; semantic improvement still unproven.

Prompt ablation7ec204c9f is implemented, not GPU-tested: upstream default remains
byte-identical; extraction_complete is explicit and recorded throughout pipeline.
Combined native/adapter/prompt/scheduling suite49/49passed after integration.
Latest locally synced report46/60:44schema-valid,2intendedrejections;18semantic
passes,26failures,2unavailable. Website refreshed; semantic regression remains
the primary issue. Remaining14 tasks still pending in this snapshot.

## Live run and isolated website cohorts — 2026-11-29 23:51 UTC

Latest synced original stream snapshot56/60:54schema-valid documents,2intended
rejections;18semanticpass/35fail/1review/2unavailable. All six new support cases
M293/M274/M283/M253/M272/M284 produced valid documents on the real model;
M287/T20 rejected. Semantic improvement has NOT been achieved.

Website f48f640f1 restarted and browser-verified: initial, boundary_v2, prompt_v3
selectors use whitelisted separate report roots. Absent cohorts show pending, no
counts inferred. Current website process started through tool session91329.
Boundary snapshot490179596 is staged, not executed; /tmp/run-boundary-v2.sh
refuses overlap with originalPID23420 and checks approved session deadline.
Original run last verified active, B-kb_1028 runtime CPU-heavy; read-only profiling
audit assigned. No early cancellation/retry or schema-size cutoff.
Field-order audit6893dc0c0:28/60source schemas affected by required-first order;
possible semantic mechanism, no ordering implementation change yet. New60 source
rubrics33/60complete with398leaf evidence entries; suite still provisional.
Gates3/7.

## Additional proven branch-order issue — 2026-11-29 23:56 UTC

M284/M276 source-correct references remain globally reachable, but branch-specific
property ordering implicitly selects the wrong branch when the model emits the
controller key first. General controller-first dispatch fix assigned to OCaml
implementation agent, with CPU prefix/branch tests. Staged490179596 snapshot and
/tmp/run-boundary-v2.sh are ON HOLD; do not launch before replacing with tested
compiler-fix revision. No boundary_v2 GPU evaluation has started. OriginalPID23420
last confirmed live at25m41s, processing B-o60293 after one B-kb1028 deadline.
B-kb1028:295.66s maskhost vs5.63s GPUdecode,196sampledtokens; partialJSON retained.
Do not call this infinite looping without evidence.

## User architecture clarification — new GPU cohorts held

The user emphasizes explicit semantic choices and deterministic structure, with
local masks only where necessary. Whole-document streaming is an exploratory
ablation, not the chosen replacement architecture. MODEL_GENERATOR_REVIEW.md
records the contract and unresolved hole grouping/presentation decisions. Do not
launch boundary_v2/prompt_v3 merely because the automatic goal continues. No new
cohort has started. Finish/preserve current original60, sync, then stop unused GPU.
Do not mark the overall goal paused without explicit user instruction; independent
source audits, results preservation and design documentation remain useful.

## Original60 complete; GPU stopped — 2026-11-30 00:02 UTC

All60 result records synced locally. Final initial-stream outcomes:56schema-valid,
2generation_deadline (B-kb1028/B-o60293),2intended compilerrejections (M287/T20).
Semantics18pass/37fail/1review/4unavailable; versus oldours5repairs,13regressions,
12stablepasses,19persistentfailures,11noncomparable. No semantic improvement.

Maintained --stop tooling synced entire remote checkout, verified0remainingdiffs,
and stopped e647g8ch1gx0uo at00:01:42UTC. Resolve subsequently reports EXITED.
Guard remains enabled; no new run/session started. New billed session requires
explicit approval. Boundary/prompt cohorts are held for architecture discussion.
Controller-first compiler93713b37a has3focused+60regression tests anddunepass;
not GPU-evaluated. Trace viewer d3079ad6b exposes exact token/forced-span evidence.
New provisional60 source review e1f054cab now60/60,1437rubric records,60/60CPU
compile; linking/runtime/scorer/feature-sourcing gaps still prevent fullfreeze.
Gates remain3/7.

## Deterministic semantic questions — authorized original60 run

New user-authorized work is on `codex/semantic-question-lowering`; the earlier
automatic goal remains paused. The new interface has atomic optional scalar/list
answers, whole simple lists, stable category indices, resolved-value acknowledgments,
and local constructor masks. Complex records remain decomposed. See
SEMANTIC_QUESTIONS.md for the exact implemented scope and limitations.

40 focused CPU tests pass; existing sequential/artifact regression checks also
pass. All original60 schemas retain the expected dispositions:58 compile/certify
and reach native semantic ready, M287/T20 reject,0 discrepancies. Original M052,
M262,M219 references remain reachable. Real Qwen vocabulary smoke on M262 passes
all scripted target tokens and schema validation. None establishes model accuracy.

User approved one >=24GB RunPod GPU <=$2/h for <=2h, reasoning off, ours only,
original60,no retries. Created njqivbu3nd6ux7 (L40S48GB,$1.09/h plus storage),
2026-11-30 00:59:03UTC. Guard remains enabled, deadline02:59:03UTC.
Frozen generation source4eb8ee2b8d1611113cdc9df791b57dfd5bda4850; source archive
SHA256ed516c293805286e6f23177e1ca7e0fda8b87fb2850b2abeaf9185dd9a7842bc.
Remote root/work logs `/workspace/semantic-questions60`; new local cohort
`experiments/results/20261129_original60_semantic_questions`. No baseline reruns.

### Approved scalar-map follow-up session — 2026-11-29

- User approved one GPU>=24GB, <=$2/hour, <=2hours, original60, Qwen3-8B reasoning off, ours only, no retries.
- Selected pod `b48ocqs0aju9cv`, L40S48GB, $1.09/hour plus storage. Session deadline 2026-11-29 22:32:46 America/Chicago. Lifecycle guard enabled.
- Frozen measured source `ccf6d796d`; source archive/session metadata and launch script saved under `experiments/results/20261129_original60_semantic_maps/host/`. Source/hash manifest captured by runner.
- Remote root `/workspace/semantic-maps60`; new local result cohort `experiments/results/20261129_original60_semantic_maps`. Original semantic-question results immutable.
- Preparation underway. Guard sync-up initially lacked nested parent directories; those were created and maintained sync rerun. No model generation or results affected.
- Website cohort `semantic_maps`; pending until raw outputs sync and derived reports are generated locally.

- Scope correction during analysis: frozen scalar-map candidate also expands union metadata in non-map optional questions (B451 host; B831 averageValue). No code or raw results changed mid-run. The cohort is labeled as combined grouping+metadata, not a clean map-only ablation; masks remain subject to independent audit.

- Scalar-map session completed:60results, exit0, full checkout/artifact sync verified with zero differences; GPU stopped03:01:58UTC (21:01:58local). Final reviewed counts35pass/23fail/2unavailable;58schema-valid,2intendedrejects,zero runtime failures. Source-reviewed B831 failure retained for its changed exact output.
- Confirmed reference metadata loss repaired locally after the frozen run; pending size audit and model evaluation. Research now includes primary literature, upstream task-quality/provenance checks and sampling/RNG audit.

- Post-run metadata-repair gate:61focused/integration/report tests pass. Cumulative exact-Qwen trace replay then found B899 grows29,453→36,047input tokens (32,768window); this full-description variant is NOT approved for deployment. A deterministic concise annotation gloss is being tested, with complete schema/descriptions retained in initialcontext and masks untouched.

- Final CPU repair gate: concise leading-sentence gloss applies only to newly recovered missing descriptions; complete initial schema and all constraints stay unchanged. Pinned-Qwen replay of58cases/1,065calls reproduces oldinputIDs exactly in the control and keeps every repaired savedpath within32,768. Largest repaired context30,964including savedoutput,1,804tokens headroom. This does not guarantee identical future model paths. No additional GPU session started.

## V2 preservation and pre-GPU budget gate — 2026-11-30 14:24 Central

User requested current results preserved as v2, semantic sweep, then a new run
only after all target tasks pass local AOT admission and adversarial completion.
New contract recorded in V3_COMPLETION_GATE.md. No new GPU cohort launched.
Existing v2 Mistral/Nemo workers remain active within their original guarded lease.

Frozen v2 snapshot: experiments/results/20261130_short_context60_v2, 985/1200
records at capture; Qwen cohorts complete, other models partial. Semantic sweep
keeps original outputs/scores immutable; summary is a separate derived artifact.
Admission refusals and deadlines are unscored, not semantic successes.

Framing defect repaired in fa48882de: legal newline whitespace inside semantic
values no longer breaks NDJSON transport. 54 regressions pass. GPU source remains
unchanged. Earlier local adversarial sweep stopped and marked revision-transition;
its partial results are not a single-revision completion proof.

New explicit 256-byte default budget audit across all60/fourtokenizers is running
in experiments/results/20261130_budget256_admission. Collection bounds unchanged.
All60 reference scalar wire sizes are <=256 bytes (diagnostic, not full reference
reachability). M262 pilot admission bound8091 tokens versus ~69531 previously.
Actual adversarial M042 passes under corrected runtime with boundary refusals;
M262 actual adversarial execution pending. Full CPU sweep follows passing pilot.
No universal guarantee or all60 completion gate claimed yet.

## M286 adversarial conformance investigation — 2026-11-30

The reported SCHEMA_VIOLATING_SEMANTIC_SUCCESS was reproduced and isolated to
an independent validation-oracle false negative: generated Decimal('1.200')
was compared against schema maximum Python float1.2. Under JSON decimal numeric
semantics these are equal. Root independently parsed the original schema with
Decimal and validated the unchanged saved output: zero schema errors. Its herbal
conditional and sweetener branch requirements are satisfied.

Fix exact bound/equality assertions in the independent oracle, not the generated
output, compiler plan or token masks. Preserve raw failed test and save corrected
production-adversary rerun separately. Bounds-neighbor tests must still reject
actual excesses and exclusive-bound equality. Numeric core/oracle regression
suite34passed during investigation. Full corrected replay and equality regressions
pending; no universal proof or completed GPU gate claimed. Remaining CPU observation
timeouts and large static-menu context refusals remain separate unresolved gates.

M286 corrected production replay completed:470tokens,9holes,81.67seconds,
native-context admission and both boundary-refusal tests passed. Output is
byte-for-byte identical to the previously invalid-labelled diagnostic. Commit
6c7987c4f fixes exact numeric bound and equality semantics in the independent
validator, with10newtests. No generation algorithm, schema, or mask weakened.
Original failing record retained; corrected cohort20261130_budget256_oracle_corrected.

## Restored sequential interface and strict repeatability — 2026-12-01

User requested the strongest original60 prompt and deterministic runtime testing.
Commit d8e98ef40 restores the frozen typed schema-hidden sequential default for
PreparedSchema.generate_semantic and the evaluation CLI. Explicit historical
schema-context/template arguments retain their meaning. Schema/mask rules unchanged.
Strict reproducibility is opt-in: deterministic PyTorch errors, math SDPA, TF32
and reduced precision reductions disabled, fixed seed/threads/workspace. Runtime
settings recorded. Exact prompt/output tokens, mask hashes and final JSON compared
across fresh-document repetitions; no majority selection. 33 integration/runtime
checks passed, then all8launcher checks passed after adding reproducibility routing.

Vista job1185939: CCR26042, one gh-dev node,02:00:00; latest state PENDING(Resources),
no scheduler start estimate. qdevelopment MaxWall verified02:00:00. SSH authenticated.
PilotQwen3-8B BF16,reasoningoff,mask2,three independent executions each of M179,M052,
M364. Run20261201T180000Z__prompt_reproducibility_tacc_pilot; remote stdout
/scratch/11504/ravitejg/headroom_results/prompt-repeat-1185939.log.
No GPU result or cross-hardware bitwise guarantee yet. Request-owned AOT context
certificate for the restored typed template remains unresolved; existing short
prompt certificate must not be reused for it. This is a diagnostic repeatability
pilot, not the completed production admission gate. Raw outputs must be synced
before local analysis. Do not start another allocation while this one is queued.

## Original60 strict three-system comparison — 2026-12-01

User authorized strongest-template ours versus XGrammar versus unconstrained on
sameoriginal60, semantic and schema scoring, estimate required before submission.
Estimate announced45–90minutes GPU plus queue;onegh-devnode02:00:00.
Pilot1185939 completed5m03s;37rawfiles synced and inventory verified. M179/M052/M364
allthree repetitions each identical prompt/output tokens, recordedmaskhashes and
JSON;9/9schema-valid. Semantics M052pass,M179/M364fail. No crosshardwareclaim.

Implementation8f71ab7ee: original60_deterministic_comparison,180cells,greedystrict,
reasoningoff,Qwen3-8BBF16,schemahidden typedseed forours,orderedXGjumpforward,
onegeneration/cell,noretries. Sameautomaticsemantic scorerallmethods;singlefence
semanticextraction logged without relaxing schema validity. Compilation/request/
validation timings separate;tokens/maskmass retained.15checkspassed,dryrun60tasks.

Vista1186305 submittedCCR26042,1gh-devnode,02:00:00. LatestPENDING(Priority),tentative
start2026-12-01 14:55:46Central. Run20261201T201857Z__prompt_comparison_tacc_full;
stdout/scratch/11504/ravitejg/headroom_results/original60-1186305.log. Inspectfirst
three-systemgroup;syncrawbeforeanalysis. No new measured results yet. Typedprompt
AOTcontextcertificate remains unestablished, diagnostic run labels this explicitly.

## Original60 deterministic comparison complete — 2026-12-01

Job1186305 COMPLETED exit0 after01:07:54. All180cells recorded. Synced cohort
20261201T201857Z__prompt_comparison_tacc_full; inventory verified919files locally.
Automatic scores (no prior manual-review overlays):
ours:58valid_completion,2expectedcompilerrejects(M287,T20);semantic32pass18fail,
8review+2nodocument;32joint. No observed runtime incomplete/invalid generation.
XGrammarordered:51valid,4schema-invalid,1invalidJSON,4generationdeadline;
semantic25pass24fail11unknown/nodocument;25joint. DeadlinesM287,M290,M324,B47.
Plain:57valid,2schema-invalid,1invalidJSON;semantic39pass10fail11unknown;39joint.
Allgeneratedrows do_sampleFalse,top_p1,top_k0;startup strictmathSDPA enabled,
TF32/reducedprecision reductions disabled,deterministic errors enabled.
Requesttime totals excludingprep/validation:ours1035.59s,XG1826.33s,plain612.15s;
these totals include deadline costs and aren't matched-valid speedup estimates.
User-facing reviewed38 from priorcohort must not be compared directly to these
newautomatic counts. Review XG errors/forcedspans before interpreting causation.

## Deterministic local-question renderer — 2026-12-06

Implemented opt-in `deterministic-local-v1` bundle; legacy default and historical
results remain unchanged. Initial context/history, answer grammars, masks, and
ordering are unchanged. Action-specific stems, deduplicated conjunctive local
constraints, required-constant controller labels, and object field tables.
51 targeted CPU tests passed, including real-schema lowering and native-mask
integration. No GPU execution or semantic-improvement claim. Preview:
DETERMINISTIC_LOCAL_RENDERED_EXAMPLES.md; contract: DETERMINISTIC_PROMPT_REVISION.md.
Typed AOT context admission remains an existing unresolved gate. No new global
goal gate is claimed complete by this renderer-only change. Next: user review of
prompts, then separately authorized evaluation. Learned field descriptions and
semantic dependency suggestions remain deferred.

## GH-dev local-question original60 submitted — December 6, 2026 Central

Authorized ours-only evaluation submitted as Vista job1198940, one node gh-dev,
02:00:00, accountCCR26042. Run20261207T035427Z__prompt_comparison_tacc_full
(UTC identifier). Source05bb8fa2bd87ce7396784dcc36d4e35db74a5c29;
EXPERIMENT_MODE=local_prompts; Qwen3-8B BF16, strict determinism, greedy,
reasoningoff, original60, no retries, new deterministic-local-v1 bundle.
Scheduler history inspected December6: the prior other-model full extension was
not submitted; only1185939 and1186305 appear since December1. Earlier12-task
screens must not be presented as that full extension.

## Local-prompt original60 completed and verified — December 6, 2026 Central

Job1198940 COMPLETED exit0 in22m26s. Synced run
20261207T035427Z__prompt_comparison_tacc_full; verified193inventory files.
New ours:58valid completions,2compiler rejections,0deadlines/invalid completions.
Automatic semantics30pass/23fail/5review plus2rejections; old matched ours
32pass/18fail/8review plus2rejections. Same reference-facts-v2 hash. New renderer
is not an accuracy improvement overall and must not replace the control by claim.
Request time925.16s vs1035.59s; generatedtokens6086 vs6696 (separate allocations).
M364 now includesaccuracy7 and odor mildanise (paraphrase review). M296 recovers
sugar/presentation but chooseschicken instead ofbrisket. T03 emits1of3records.
Next: inspect precise changed decision chains before further renderer changes.

## CPU reachability and fixed prompt screen ready — 2026-12-07

Saved report:experiments/results/20261207_local_mask_audit/report.json.
35 CPU probes on actual saved Qwen vocabulary/native masks:12correct-wire replays
passed (six cases,two tokenizations). Twelve equivalent formatting probes were
rejected (Unicode escapes8,record order2,record whitespace2); these are canonical
wire restrictions, not lost semantic values. Script exits1 on the8Unicode probes
whose initial expected acceptance exposed this restriction; retain the findings.
All object-wrapper/short-string/insufficient-budget negative probes rejected.

Separate fixed renderer candidatesv2-scalar,v2-presence,v2-order,v2-combined,
legacy andv1preserved. Local tests35pass. Frozen12-task screen48generations,
Qwen8BF16,greedy,reasoningoff,strictdeterminism,ours-only. GPUauth pending.
Runtime scalar collections are not implemented by this prompt-only checkpoint;
uniqueness suffix feasibility and incremental array reservation remain separate
subsequent work. No new completion or semantic-quality claim.

## Authorized GH-dev prompt screen submitted — December 7, 2026 Central

User refreshed MFA and authorized the prepared two-hour, one-node GH-dev screen.
Vista job1201169 is PENDING (Priority), not yet generating. Run identifier:
20261207T211724Z__prompt_comparison_tacc_pilot; source
dd116ec3c22788591fb1725d81f5969a5996bf41. AccountCCR26042, gh-dev, one node,
eight CPUs, two-hour allocation. Frozen12 tasks times four variants =48 documents;
scalar wording, optional-parent child descriptions, canonical record prompt order,
and their combination. Qwen3-8B BF16, strict deterministic greedy decoding,
reasoningoff, mask2, ours-only, no retries. Original context/history and masks
remain unchanged. No new global completion gate is claimed. Next: verify runtime
startup and frozen screen manifest, then sync raw results before analysis.

Status follow-up: the existing SSH master answers its local control check but the
remote scheduler/log query stalls. A fresh noninteractive connection reaches Vista
but requires authentication. Cancelled only the stalled status-query client; no job
cancellation or resubmission. Current scheduler state and semantic results are
unverified; no local copy of this run exists yet. Fresh MFA is needed to retrieve
job1201169 and its outputs. The last verified state remains queued.

## Prompt screen completed and locally verified — December 7, 2026

Fresh MFA restored the original tacc control socket. Job1201169 COMPLETED exit0
in21m13s; all161 files synced and inventory-verified. All48/48 documents are
schema-valid completions, greedy/reasoningoff/no retries. Automatic semantic
pass/fail/review: scalar6/3/3, presence3/7/2, order3/7/2, combined6/2/4; savedv1
on the same12 is3/7/2. Source inspection supports9/12 combined versus4/12v1,
retaining automatic scores and distinguishing analyst review from user approval.
Scalar formatting repairs calendar/M176/M267; presence restores M086 habitat.
M296 category, T09 omitted fields, M219 repeated think markers remain failures.
See LOCAL_PROMPT_SCREEN_RESULTS.md for evidence and caveats. No universal
completion gate or full60 semantic-improvement claim is established.

## V3 templates and original60 submitted — December 8, 2026 Central

Committed v3 general stems and exact literal category answers at0dd586841.
Literal inventory is linked into an exclusion-capable DFA before generation;
active menu labels map injectively back to original runtime indices. CPU tests40
pass, including cross-field label exclusion, conditional branch identity, Unicode,
shared prefixes, and pilot gate/no-repeat scheduling. Historical renderers remain.
No semantic success claim from these CPU tests. T09 scalar-record execution is not
implemented by this prompt revision.

Authorized Vista job1203529, accountCCR26042, one gh-dev node, two hours;
run20261208T162824Z__prompt_comparison_tacc_full. Last observed PENDING(Resources).
Qwen3-8B BF16, greedy, strict deterministic settings, reasoningoff, mask2, no retries.
Twelve diagnostic tasks first; continue remaining48 only with12 valid completions
and at least6 automatic semantic passes (the previous combined-template count).
All results retained. Original60 corpus unchanged; no baseline reruns.

Additional prepared-artifact and exclusion tests12pass (52 targeted tests total).
Local monitor started in exec session72867 via /tmp/watch_prompt_v3_1203529.py:
checks job and syncs available raw results every60s, verifies final inventory, and
stops after terminal job status or four hours. It does not submit/retry GPU jobs.
Initial scheduler estimate10:57:51 Central December8 is provisional; job pending.

Mask changes and outstanding restrictions are recorded in MASK_FIX_LOG.md.
The new literal-menu exclusion and byte-bound errors were caught during local
development; they are not asserted to explain old semantic failures. T09 ordering
and M219 string repetition remain unresolved by mask changes in v3.

## Fieldwise uniqueness runtime — December 8 local implementation

Compiler retains canonical record field-name metadata; runtime asks individual
scalar values for distinct and distinct-matching records, with global constructor
frontier masks preserving unique feasible completion. Dictionaries also use
individual key/value calls. No whole-record fallback for old artifacts lacking
metadata. Context bounds updated for increased hole count, with conservative
byte/property-derived bounds; preflight schema-context default aligned with actual
semantic generation. 60 runtime/compiler regressions and51 context tests passed;
OCaml runtest passed. Additional small-domain test confirms same IDs can coexist
when another field differs. Actual T09 completes schema-valid under the local
completion-resistant selector. GPU semantics/performance not measured for this
revision; do not mix with frozen job1203529.

Comparison runner now accepts both XGrammar ordering settings, with forced-token
execution enabled for either. Added any-order routing to preparation and CLI;
prior frozen GPU runs are unchanged. Runner tests cover four distinct systems and
no retries. No new baseline GPU run was launched in this revision.

## Job1203529 completed: full60 results verified — December 8

The monitor observed COMPLETED and synced all60 rows, but final verification failed
because it copied a zero-byte `.pending-0daf1hgp` temporary file mid-write. The
extra file was absent from the GPU inventory. Moved only that stale empty file to
/tmp; all196 inventoried files now verify against the GPU-generated hashes. No raw
result was edited. The reporting/verification issue was not surfaced promptly;
submission alone is not completion of experiment follow-through.

V3 prompt-only outcome:58 schema-valid completions,2 compiler rejections (T20,
M287),0 invalid/incomplete outputs. Automatic semantic34pass/15fail/9review plus
2no-document. Previous localv1:30/23/5 plus2reject; all30 automatic passes retained.
New automatic passes:calendar,M267,M296,T03. M219 no longer emits repeated think
markers, but adds surrounding sediment facts to notes_ref: retain source review.
T09 still fails (this run predates fieldwise-record runtime c790c12eb).
Compared saved Qwen8 controls:orderedXG25 automatic semantic passes, plain39;
remaining baseline reviews unresolved. Request seconds851.48 excluding preparation
and validation; generatedtokens6089. Summary saved under the run's analysis/.

Follow-through requirement: monitor through terminal status, exclude `.pending-*`
from incremental sync, verify final inventory, and report completion or verification
failure immediately while working. Do not treat a running monitor as a delivered
result. No current GPU experiment remains running under this job.

## 2026-12-08 — remove identifier-padding advice
New deterministic-local-v4 retains v3 category and parent/child rules but removes minimum-length wording expansion advice. Ordinary schema length restrictions and masks remain. V3 is frozen for reproducibility. Added explicitly adapted M219 identifier fixture under experiments/specs/adapted_development; original benchmark and raw scores unchanged. No GPU rerun yet.

## December 8 — preserved-prompt admission and results handoff

Fixed the experiment runner's missing whole-request context admission (9ec93b66b). Deterministic-local-v3/v4 schema-omit prompts retain their original token sequence; admission precedes generation. 56 targeted tests pass. All eight frozen Mistral context-exhaustion configurations refuse admission with the pinned tokenizer/original policy and 32768-token window in a separate CPU-only regression. Bounds are very conservative; feasible-request coverage and a universal proof remain unresolved. Original GPU outcomes are unchanged.

Saved verified presentation exports to `/Users/tejguntuku/Desktop/SchemaMason Results - 2026-12-08`; explanations and evidence live in `experiments/results/schemamason-20261208/analysis/handoff/` and `experiments/results/schemamason-context-admission-20261208/`. No new GPU session. Prior broader-goal gate count remains 3/7; this repair does not establish the remaining completion/performance gates. Next work: tighter bound coverage and matched GPU validation of the operational optimizations.

## December 8 — actual Mistral adversarial CPU termination regression

Code 38478d672. No GPU provisioned or inference performed. Actual pinned Mistral-7B tokenizer/vocabulary, production masks, original v3 prompts/policy and 32768 context: all eight context-exhaustion configurations and B-kb_859_Normalized (the timeout) reject before selector calls. Admitted 12-character string control resists EOS and terminates schema-valid in 15 tokens. Static prompt overcounting discovered by the control was reduced without changing prompts/legal choices. 56 targeted tests pass.

Final evidence: `experiments/results/schemamason-adversarial-termination-v3-20261208/REPORT.md`; two earlier CPU control-refusal attempts are preserved. Desktop folder now includes Adversarial Termination Check.md and evidence, with a refreshed verified ZIP. Original 960 GPU rows remain unchanged. Universal contract remains unproved (broader gates unchanged at 3/7); require finite progress and continuation-feasibility across every supported transition, mandatory admission at deployed entry points, and distinguish token termination from a hard wall-clock SLA.

## December 9 — matched GPU performance pilot completed and stopped

Pod 2wsht7gif0k1rr (one Secure L40S, pinned Mistral Nemo BF16) completed all120 measured requests: six admission-eligible original tasks × two versions × two end-to-end regimes × five repetitions. All schema-valid; every prompt/output token sequence and serialized output matches across versions, regimes and repetitions. Maximum cell CV2.35%, so no extension to ten. Mean compile-included latency8.118→7.909s (2.6% lower); mean precompiled4.649→4.426s (4.8% lower). Primary median per-task precompiled speedup1.0293× missed the frozen1.05× expansion gate; no full rerun launched.

316 result files SHA256-verified on the Mac. Lifecycle sync reported zero diffs for sources/results. Pod confirmed EXITED at00:25 Central, approximately$0.59 compute plus storage; guard remains enabled. Reports/figures/CSV: `experiments/results/schemamason-performance-20261208/analysis/`; easy copy: `/Users/tejguntuku/Desktop/SchemaMason Results - 2026-12-08/GPU Performance Pilot/`. Website: `/schemamason-report/performance-pilot/index.html`, linked from the main dashboard. Original960-cell scores remain unchanged.

Important blocker from full CPU coverage audit: zero admitted tasks on Qwen8, Qwen14 and Mistral7 (59 context refusals plus1 structural rejection each); Nemo admits14/60. The current sufficient bounds are too restrictive for meaningful full comparison. Tighten sound per-hole bounds without changing prompts, legal choices or token limits, then repeat the CPU coverage audit before GPU scaling. Historical five-repeat/two-regime full-run projection ~$47.89 compute before setup/storage exceeds the earlier$15.60 limit. Universal termination proof and broader gates remain unresolved (prior count3/7 unchanged).

## December 9 — prepared admission runtime optimization

Moved schema/profile/context-envelope construction and immutable artifact hash-prefix work into prepared-handle construction and disk load. Request-specific bounds, counters and certificate hashes retain exact baseline behavior. 70 targeted regressions pass. CPU benchmark: six frozen tasks × Nemo/Mistral7 pinned tokenizers × five alternating pairs; all certificates identical to aedd5f73c. Local admission mean Nemo 180.42→0.50ms, Mistral7 110.46→0.50ms. These are CPU admission measurements, not GPU end-to-end gains. Evidence: `experiments/results/schemamason-admission-reuse-20261209/`. No new GPU resources; original experiment untouched. Conservative admission coverage and formal proof remain unresolved; broader gates3/7. Next: local-hole setup/transport, then matched GPU validation.

## December 9 — prepared local vocabulary serialization

Moved immutable local vocabulary conversion/serialization into prepared-handle construction/load, preserving exact protocol bytes and per-document native validation. Actual pinned Nemo vocabulary (131072 tokens), five alternating CPU pairs: mean1056.08→1.20ms; preparation1.087s, retained prefix3.625MB. This excludes native transfer/registration and is not GPU end-to-end evidence. 25 targeted +18 additional tests pass. Broader map suite has10 failure records across15 tests; all reproduce with the previous adapter, outside the prepared path. Map behavior remains unresolved. Evidence: `experiments/results/schemamason-vocabulary-reuse-20261209/`; Desktop copy: `SchemaMason Results - 2026-12-08/Prepared Vocabulary Optimization/`. No new GPU session; prior stop confirmation unchanged. Prompts, outputs and mask diagnostics match on resident/disk-loaded regression paths. Gates3/7 unchanged; next matched GPU timing, with existing admission-coverage blockers retained.

## December 9 — termination stress and admission v4

444 admitted executions terminated schema-valid;0 execution failures/timeouts.188 normal-window real-tokenizer runs across four pins,64 explicitly large-window Mistral diagnostics,192 generated-schema/reference-byte runs. Real cohort separately88 context refusals and4 unsupported preparations; all original8overflow+1timeout configurations refuse before execution on all four pins.77 focused regressions pass; recorded traces fit envelope/context/hole bounds. Finite evidence, not proof or semantic scoring. Two harness-only startup failures preserved with corrected separate runs.

Admission v4 bounds mutually exclusive instruction branches by max and omits non-rendered category constraint paragraphs, without prompt/mask changes. Full240-case CPU audit Nemo18/60 admitted (previous14); other three models still0/60. Conservative coverage remains a major blocker. Evidence `experiments/results/schemamason-termination-audit-20261209/REPORT.md`; raw cohort directories linked there. GPU ubm0odyd1o6z88 remains active on guarded A40$0.59/h, deadline04:58Central; setup recovering a build-cleanup error, no measured cells yet. Separate frozen speed pair retains admission v3.

## December 9 — full production hole-limit adversaries

Four more actual-Mistral runs at original4096-byte holes/32768-token context all reach4096 serialized bytes and4097 selected tokens including EOS, then terminate schema-valid. Extension/whitespace preferences on unbounded strings and ^a*b$; required suffix retained. Total admitted stress executions448, zero failures/timeouts. Evidence `experiments/results/schemamason-full-hole-stress-20261209/`; updated audit report/figures/Desktop copy. GPU paired study continues on guarded podubm0odyd1o6z88; completed first24 measured rows all valid with exact paired semantic/trajectory/mask equality. Final repeated timings pending.


## December 9 — termination stress and matched runtime validation completed

448 admitted adversarial production-mask executions terminated with schema-valid JSON, including full 4,096-byte repeated/whitespace holes with the actual Mistral tokenizer. Zero admitted execution failures or observation timeouts; 77 focused regressions pass. This is finite evidence, not a proof. Admission v4 tightens branch and category-rendering bounds without changing prompts or masks: Nemo 18/60 admitted (previously 14); other three model profiles still 0/60. Conservative coverage remains a blocker.

One guarded Secure A40 session ($0.59/hour), pod ubm0odyd1o6z88, confirmed EXITED at 03:17 Central after verified sync; approximately $0.78 compute plus storage. 160 matched timing requests all valid and 80 pairs exactly equal in outputs, prompt/output IDs and mask diagnostics. Task-balanced precompiled mean 7.2406→5.6504s (22.0% lower); compile-included 14.4295→15.1206s (4.8% higher). Five repetitions, extended to ten for two noisy tasks; M-eval-052 cold-control CV remains 10.139%, so the strict full-run gate is false. All observations retained. No fresh semantic rubric scoring; equality of actual outputs is the semantic-preservation evidence on this subset.

Separate admission-v4 GPU check: 36/36 valid completions across all 18 admitted Nemo tasks; no regime or overlapping admission-v3 output/token/mask mismatch. 400 timing and 76 coverage files SHA256-verified on Mac. No full 960-cell rerun or original-score edits. Reports: experiments/results/schemamason-final-validation-20261209/analysis/ and schemamason-termination-audit-20261209/. Next: sound per-hole admission bounds and exact-mask-preserving runtime improvements; universal correctness and broad admission coverage remain unestablished.


## December 9 — user correction: token budgets are the resource contract

The user explicitly requires hole and whole-request context limits in tokens of the pinned model/tokenizer, not byte limits serving as the resource policy. Existing max_value_bytes + 1 allowances (context_plan.py and semantic_question_generation.py) are conservative byte-derived token upper bounds, not the requested tokenizer-aware budget policy. The admission overcount repair does not by itself satisfy this requirement.

Required next implementation: explicit per-hole token limits including EOS; tokenizer-linked continuation feasibility under remaining tokens; whole-request accounting for initial input, each prompt/acknowledgment/framing segment and answer tokens. Known prompt segments must respect actual tokenization boundaries. Never substitute the canonical tokenizer encoding of one output for the cost of every allowed token path. Native DFA masks already have token-distance tables, but local collection frontiers currently rely on byte-complete vocabulary plus a byte-derived allowance and require corresponding token-feasibility work. Byte lengths remain internal for serialization/schema constraints and may be derived conservatively from a token limit, but must not define the user-facing generation budget. Changing from a byte policy to a token policy creates a new versioned configuration; preserve the original benchmark and do not claim automatic output equivalence at changed budget boundaries.

Admission repair checkpoint v6: CPU audit now admits Qwen8B11/60, Qwen14B11/60, Mistral7B6/60, Nemo18/60 (previous0/0/0/18). Four actual-tokenizer original-request adversaries completed validly, including 8,299 selected tokens on the long Qwen/Mistral cases. 82 focused regressions pass. This remains a byte-policy checkpoint, not completion of the newly clarified token-policy requirement. v7 known-text tokenizer-bound edits are in progress, not a completed published result. No GPU is running.


## 2026-12-09: explicit token-budget completion checkpoint

Implemented `max_hole_tokens` (including EOS), tokenizer-linked derived wire envelopes, native local-token feasibility enforcement, preserved-context headroom admission, and whole framed-chunk pre-tokenization for fully static plans. 117 regression tests passed. Two pinned Mistral CPU adversaries terminated within 32 tokens per hole and passed context-boundary rejection. No GPU used; original measurements unchanged. See [contract and limitations](TOKEN_COMPLETION_CONTRACT.md) and `experiments/results/schemamason-token-policy-20261209/`. Full-task token-policy coverage and large-budget scaling remain open; this does not advance all broader correctness gates to complete.


## 2026-12-09: final four-GPU token-policy run launched

User authorized final four-GPU run. Four Secure pods allocated: Qwen8 L40 g062ryeblzvrhh ($0.82/h), Qwen14 L40S u28tr7do00zr0b ($1.09/h), Mistral7 L40S 3hqxf2erwpgr2z ($1.09/h), Nemo A40 kl5i5de4wo8n2i ($0.59/h). $3.59/h total; independent maintained guards active on 60-second cadence with deadlines below three hours. Setup/smoke phase; full 960-cell release requires all four smoke gates. Explicit 4096-token holes including EOS and 8-token context headroom; one attempt/cell. Runner routing 19 tests pass; CPU full-suite audits in progress. Hardware shortages necessitated mixed GPUs across models; all arms stay matched within model. Gates remain 3/7. Evidence/status: `experiments/results/schemamason-final-token-20261209/` and `experiments/results/schemamason-runpod-status.md`.


## 2026-12-09: final GPU launch blocked after safe setup stop

Nemo setup hit the mounted-filesystem `dune clean` rmdir failure. Removed the unnecessary clean (deployment excludes Mac build caches); shell syntax validates. Mistral7 passed operational four-arm GPU smoke with token-policy checks, schema conformance, prompt equality and direct timing windows; synthetic factual check remained false and visible. Full 960-cell gate was never released. Monitor synced evidence and stopped all four pods; all EXITED confirmed. All four subsequent maintained-tool restart requests failed HTTP400 for insufficient free host GPUs. No compute remains running and no automated restart is armed. Qwen14 disk retained because final shutdown sync changed; other guard syncs reported zero diffs. Original results unchanged. CPU token-policy admission audits still running locally. Gates3/7 unchanged; next step is capacity recovery and remaining three model smoke gates with the corrected setup.


## December 9 — historical timeout token-policy repetitions

B-kb_859_Normalized is the single historical Mistral7 timeout (253 calls; 300-second generation deadline). Completed token-policy audit rejects this case and all eight original context exhaustions. Five fresh CPU admission repetitions started in `experiments/results/schemamason-timeout-token-repeats-20261209/`; not GPU timing results. GPU repeats blocked by request admission, whose bound estimates 300314764 holes for this task. No new pod provisioned. Guard dry-run resolves an EXITED pod without SSH. Gates 3/7; investigate conservative structural/prompt expansion before admitted GPU repetition.

## Fresh GPU cohort — 2026-12-09T12:13:31-06:00

Two Secure A100-SXM4-80GB pods allocated via maintained interactive CREATE: Qwen8 rt6slyqmjwdsl3 and Qwen4 7y0m7my24649mc, $2.19/hour each ($4.38/hour experiment total; separate demo excluded). Both new workers launched setup with no administrative deadline. Automatic guards/stops remain disabled per explicit user authorization accepting continued billing. Per-cell 300-second generation cap remains unchanged. No scheduled cells yet. Per-model release requires all synthetic GPU smoke gates plus five-schema preparation pilot: identical token bounds/admission decisions and each preparation under 120s. This performance threshold gates experiment scaling only; it never changes compiler admission or truncates compilation. Sync/status monitor active, PID in monitor.pid. Local raw roots raw/qwen8b and raw/qwen4b; remote results /workspace/schemamason-preparation-fix/results.

2026-12-09T12:25:56-06:00: both fresh A100 models passed GPU smoke and five-case preparation pilot; full 480-cell rerun released. Slow cases now 22–32s on GPU hosts, all token bounds/admission outcomes exact. Initial13 Qwen8 matched cells retain identical status/output/prompt+output IDs. 64 regressions pass. Pilot and initial completed rows SHA256-verified locally. Status-only monitor running; guards and administrative deadlines disabled by explicit user authorization. See schemamason-preparation-fix-20261209/VALIDATION.md.

## Local AOT refusal classification correction — 2026-12-09

The eight TOKEN_FIELDWISE_COMPLETION_UNCERTIFIED records (four tasks on each Qwen model) are deliberate pre-generation certification refusals. The local resident runner now reports compiler_rejection with the original reason and hole path, rather than generic preparation_failure. Other preparation errors retain their classification. All 18 resident-experiment tests pass, including a regression requiring the typed refusal and preserving genuine loader errors. Existing raw measurements remain immutable; experiments/results/schemamason-preparation-fix-20261209/aot-rejection-classification.json records the eight corrected labels with source SHA256 hashes. Running GPU workers remain on their frozen source. No prompt, mask, admission, output, or timing change. Broader correctness gates remain 3/7.

## Final analysis — December 9, 2026

480/480 cells complete and verified; both experiment pods EXITED. Reproducible local report: experiments/results/schemamason-preparation-fix-20261209/analysis/RESULTS.md; browser dashboard: experiments/results/schemamason-preparation-fix-20261209/analysis/index.html; slide-ready PNG/SVG and all-graphs.pdf; all 480 cell records in experiments/results/schemamason-preparation-fix-20261209/analysis/cells.csv. SchemaMason: 8/60 valid outputs, 7/60 joint schema+semantic passes, 1 unresolved semantic score per model; 45 context refusals and 7 AOT/compiler refusals per model. Matched schema-valid precompiled speedup vs XGrammar: 1.484x (8B), 1.431x (4B), n=8 each; compilation-inclusive 0.792x / 0.771x (slower). One measurement per cell, no stability claim. CPU masking on M-eval-140 is 7.1–7.3s of a 14.7s request. Broader gates remain 3/7.

## Context admission overconservatism audit — 2026-12-09

See CONTEXT_ADMISSION_OVERCONSERVATISM.md. Of 45 refusals/model, 14 have small modeled hole counts but inflated generic prompt envelopes; 31 expand open-object navigation to over 100000 holes. M-eval-277 charges the same named scalar prompt 506 vs 28539 tokens across static/generic branch records. No admission change or new GPU run; preserve certified all-path upper bounds while replacing global envelopes with path-sensitive bounds. Gates remain 3/7.

## Per-hole repair validated locally; GPU pilot running — 2026-12-09

Source ac67b3785 fixes shared-path generic overcharging and enforces explicit per-hole token caps in both Python and C++ local masks. A seeded random whitespace test caught the missing C++ cap in the first patch; corrected before GPU measurements. 66 regressions and 20 real-tokenizer adversarial checks pass. Both 60-task CPU sweeps admit 13 rather than 8, recovering M-eval-277, M-eval-283, M-eval-290, M-eval-293 and T12. Forty context and seven AOT/preparation refusals remain per model. Two existing Secure A100 pods restarted at $2.19/h each; no new duplicate pods. GPU smoke/pilot in progress, full release held; guards disabled per prior user instruction. See experiments/results/schemamason-per-hole-20261209/CONFIGURATION_AND_RESULTS.md and CPU_VALIDATION.json. Gates remain 3/7.

## USER STOPPED — 2026-12-09 14:36 Central

User explicitly requested stopping work. Both experiment pods confirmed EXITED: rt6slyqmjwdsl3 (Qwen8) and 7y0m7my24649mc (Qwen4). Compute billing ended; disks retained. Both final guard syncs verified zero remaining differences. Final copies under experiments/results/schemamason-per-hole-20261209/raw/<model>/<pod>/__remote_paths/workspace/schemamason-per-hole/results/. Monitor stopped; local stress work stopped/finished. This rerun is INCOMPLETE: three GPU pilot tasks/model passed, but control M-eval-140 exposed LOCAL_TOKEN_BUDGET_MISMATCH and workers were halted. Do not claim this repair fully validated or merge the partial run into the completed 480-cell cohort. No further investigation, provisioning, or reruns authorized by the stop request. See USER_STOPPED.json.

## Presentation demo examples — 2026-12-09T21:00:51.974085+00:00

Broader correctness gates remain 3/7. Added and live-tested AOT support/budget refusals and a schema-valid but wrong invoice calculation; no core compiler/inference optimization in this change. Five additional examples and honest historical semantic failure evidence documented in root DEMO.md. Demo GPU remains running by explicit authorization; details and raw-result paths in experiments/results/schemamason-runpod-status.md. Remaining broad correctness/admission gates are not established by these curated examples.

## Local repair completed — 2026-12-09 (after user requested retry)

No GPUs restarted; experiment pods remain at their last confirmed EXITED state
(14:36 Central). Fixed stale native deployment and tightened bounded-array
context accounting without changing prompts or schema alternatives. Final CPU
audit: Qwen3-8B and Qwen3-4B each admit 15/60 (previously 13); 38 context refusals
and 7 preparation/AOT refusals remain, zero unexpected errors, no lost admissions.
70 regression tests and 8 adversarial real-tokenizer runs pass; all 190 generated
holes meet their token caps and end in EOS. No new GPU latency/semantic claims.
Broader gates remain 3/7. Results and handoff:
`experiments/results/schemamason-local-admission-resume-20261209/RESULTS.md`.
Raw CPU certificates and adversarial traces are under `cpu-final/` and
`stress-final/` in that folder; hashes recorded in `SHA256SUMS`.
