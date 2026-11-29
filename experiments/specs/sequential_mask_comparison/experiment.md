# Sequential schema generation: experiment design

Updated: 2026-11-28, America/Chicago.

**Experiment 2 now has its own authoritative protocol:** [experiment2.md](experiment2.md).
Older Stage 2 proposals below are historical. A correctness advantage with higher
latency is acceptable; latency superiority is not a gate.

## Experiment 1: internal feedback scorecard

Use the 12 `initial` tasks in review_selection.json. Witness-generation tasks
are appropriate here as isolated compiler/runtime diagnostics; report them
separately from contextual semantic tasks. Do not infer semantic usefulness from
witness success. Keep prompts and provenance visible in the inspector:
http://127.0.0.1:8771/experiment-inspector?experiment=initial

Measure each task/method: expected support, actual compiler acceptance/rejection
and reason; completion status; independent pre-gate schema validity and violated
keywords; semantic checks for contextual tasks; end-to-end time and stage timings;
all-call generated tokens, context peak, hole count and termination reason.
Use distinct labels for rejection, invalid completion, token/context exhaustion,
runtime failure and time limit. Count all attempted tasks in valid-completion
rates. Retain raw candidates even if our output gate rejects them.

Gates: no invalid documents returned; all declared-supported satisfiable tasks
complete within frozen limits; contextual tasks meet frozen semantic checks.
Report reproducible baseline failure/our-success pairs as differentiation.
Higher latency is acceptable if it buys improved correctness/completion. Both
systems succeeding means no demonstrated correctness advantage on that task.

Start with 12 tasks x one model x four systems = 48 attempts. Freeze the primary
configuration and diagnostic subset before running; repeat that subset across
three total seeds if sampling is stochastic. No retries or replacement of failed
attempts. Changes produce a new versioned cohort. Mask modes 0/1/2 and removed-mass
measurements are a separate predeclared diagnostic subset; do not confound their
instrumentation overhead with primary timing.

**Latest selection decision:** Main experiment: **60 native-text upstream tasks
and 60 distinct schemas**, comprising 23 Benchson and 37 mdonigian. The five
ExtractBench research-paper tasks were replaced at the user's request with
unchanged extraction tasks eval-269, eval-274, eval-283, eval-287 and eval-324.
No PDFs, PDF-to-text adaptations or authored wrapper prompts remain in the main
set. This supersedes the prior PDF/document selection below; do not claim a
long-document evaluation. See `review_selection.json` and
[task inventory](../paper_additions/inventory.json). All schemas and upstream
references validate under the stated policy. Per-task semantic rubrics and run
budgets still need freezing. Prior development exposure is disclosed.

**Status:** agreed design choices and a proposed evaluation matrix. The final task
selection, budgets, reasoning protocol and GPU allocation are not frozen. This
document does not authorize a GPU launch or claim a completed new experiment.

## Questions

1. Does separating deterministic JSON construction from semantic hole filling
   improve valid task completion relative to unconstrained decoding, XGrammar and
   llguidance? Where does it instead reject, fail, or cost more?
2. How do masks, reasoning and compiled-artifact reuse affect
   correctness, completion, semantic quality and execution cost?
3. Which schema features and task characteristics explain the outcomes?

The architecture is not assumed to win. Preserve negative results and report
coverage, validity, completion, semantics and latency as separate dimensions.

## Accepted choices versus implementation status

| Choice | Decision/status |
|---|---|
| Sequential interaction | Task/source/reference schema once; later turns ask typed questions with descriptions, options and restrictions. Prior answers remain in one conversation. Implemented as `sequential-holes-v1`; GPU evaluation pending. |
| Mask mode | `0`: unmasked; `1`: syntax/basic types; `2`: full supported hole domain. Implemented and locally tested. Same prompts across these modes. |
| Reasoning | **Explicit experimental knob**, accepted by the user. Proposed primary is off; on is a separate ablation. The new sequential runner currently disables thinking and has no reasoning-on implementation. |
| KV reuse | Reuse actual conversation token prefixes within one document. Implemented locally in the resident Transformers Session. It is not cross-task answer reuse or an SGLang/vLLM integration. |
| Artifact reuse | Independently vary reuse of compiled schema artifacts. Do not call this KV reuse. New sequential entry points currently compile fresh; exposing the controlled reuse condition remains work. |
| Mask-table cache | A third mechanism. Hold its policy fixed while isolating the other caches; record preparation, hits/misses and cache state. |
| Retries | None. Invalid answers, exhaustion and runtime failures end the attempt. Fixes require a new version/cohort, never replacement of failed measurements. |
| Scope | Preserve the declared compiler feature policy and generation limits. No silent weakening to accept benchmark schemas. |

### Reasoning-on contract to finalize before execution

Specify the model-supported mechanism (native reasoning channel versus explicit
planning), reasoning placement and token allowance in the manifest. Do not label
an arbitrary prompt asking for reasoning as identical to native reasoning. Record
reasoning and final-answer tokens separately and include both in cost accounting.
Masks apply to final answers, not unrestricted reasoning text. The generator
consumes only the final decoded answer. Do not manually copy earlier reasoning
into each new question. History handling must match the backend and be recorded.

Do not introduce a mandatory initial whole-document reasoning response into the
primary sequential protocol. A change to this choice is a separately named
protocol ablation. Apply a documented, comparable reasoning policy to baselines;
the existing historical replay runner still uses its old baseline reasoning pass
and therefore does **not** yet implement the proposed reasoning-off comparison.

## Cache and mask study: revised decision (2026-11-28)

KV-prefix reuse stays enabled. Drop the KV-on/off ablation. Record actual reused
tokens and cache configuration as instrumentation, not an experimental factor.
This supersedes earlier factorial cache proposals in this document.

### Compiled-artifact reuse across distinct tasks

Keep the main 60-task feature-coverage cohort. Add a separate target cohort of
5–10 exact schemas with 5–10 distinct upstream extraction tasks per schema,
subject to source availability. Do not manufacture tasks or silently substitute
similar schemas. Current main set: 60 exact schemas. An audit of all 109 extraction
records in the pinned mdonigian corpus found 109 distinct exact schemas, so that
corpus cannot supply the proposed repeated-schema cohort. PDF tasks remain
excluded. Cohort selection is unresolved; it is not an implemented experiment.

Compare cold compilation per request against one compilation reused across tasks.
Run both conditions end-to-end with KV-prefix reuse enabled within each task and
fresh task conversations. Use the same task order, prompts, limits and artifacts.
Allow baseline artifact caches too. Report first-request latency, subsequent-task
latency, amortized end-to-end latency, compilation/link/load times, hit counts and
artifact size. Include the initial compilation in amortized cost. Cluster
uncertainty by schema, rather than treating tasks sharing a schema as independent.

Cache identity must include schema annotations used for prompt generation,
resolved reference contents, compiler version, dialect/profile and generation
limits. Token-aware artifacts additionally require tokenizer identity. Source
facts and previous model answers must not leak through schema-artifact reuse.

### Hole-mask diagnostics

Compare modes 0 (unmasked), 1 (syntax/basic types), and 2 (full supported local
constraints), with identical prompts and limits. Record per-token removed mass
from temperature-scaled probabilities before top-k/top-p and masking. Report
sum, mean, quantiles, blocked-argmax frequency, answer length, local validity,
final schema validity and semantic quality, broken down by hole type.

On the same valid prefix, compute syntax-removed mass and additional mass removed
by full constraints using shadow masks. Different mode trajectories are not
matched prefixes. Sum of removed mass is a diagnostic, not the probability of an
invalid sequence. High mass can reflect necessary enforcement, prompt mismatch,
or false exclusion; low mass does not prove mask correctness. Independently test
known-valid values and their tokenizations, including EOS/boundary behavior, for
false exclusion. Separate diagnostic-instrumentation overhead from timing runs.

### Next steps: parallel compilation within one schema

Deferred until after the current evaluation. Parallel compilation here means
parallelizing work within a single schema, not compiling different schemas in a
worker pool. It is not part of the current experiment or an implemented feature.

Profile independent domain/mask preparation, preserve dependency ordering, and
merge results deterministically. Compilation-local mutable caches need isolation
or synchronization. Validate artifacts and rejection behavior against serial
compilation; measure individual cold-start latency, CPU time and peak memory.

XGrammar documents within-grammar multithreading:
https://github.com/mlc-ai/xgrammar/blob/main/docs/start/workflow_of_xgrammar.md

## Proposed initial task set: 24 tasks, not yet frozen

| Group | Count | Selection rule and interpretation |
|---|---:|---|
| Known difficult cases | 8 | Previously observed invalidity, incompletion or rejection; diagnostic effectiveness, not representative population performance. |
| Existing semantic tasks | 8 | Four original Benchson create-by-description tasks and four original mdonigian contextual/extraction tasks. |
| Untouched evaluation tasks | 8 | Select by schema-feature/size strata and fixed seed before inspecting new outcomes. Include ExtractBench only when complete inputs and scoring material are available. |

Proposed known-difficult IDs: `benchmark-stress-12`, `benchmark-stress-26`,
`benchmark-stress-42`, `benchmark-control-04`, `benchmark-control-16`,
`benchmark-control-19`, `benchmark-stress-27`, `benchmark-stress-43`.
Their source schemas and historical witness prompts are in
[the headroom manifest](../headroom44_202012/tasks.json).

Proposed semantic candidates already present in
[the expanded manifest](../expanded_comparison/tasks.json):

| Local ID | Benchmark / upstream ID | Original task |
|---|---|---|
| `T01` | Benchson / `generate_calendar_event_ede388c2` | Extract conference facts from an announcement. |
| `T03` | Benchson / `o12087` | Construct three user-score records from a description. |
| `B-kb_899_Normalized` | Benchson / `kb_899_Normalized` | Construct a Kubernetes RuntimeClassList from configuration prose. |
| `B-kb_451_Normalized` | Benchson / `kb_451_Normalized` | Construct ingress routes with numeric and named service ports. |
| `T06` | mdonigian / `eval-255` | Extract maturation facts with a conditional culture-lineage field. |
| `T10` | mdonigian / `eval-113` | Construct a nested aquarium monitoring record from supplied measurements. |
| `T12` | mdonigian / `eval-415` | Construct a radio log with patterns and an FT8-dependent field. |
| `T19` | mdonigian / `eval-205` | Extract a seed accession and nested batch records. |

These are candidates, not declarations of present whole-task support. Retain
compilation rejections in denominators; do not replace a task because it loses.
Do not pool the three selection groups into a representative-corpus claim.

### Provenance and semantic scoring

- Preserve upstream IDs/records, original and effective schema hashes, exact
  prompts/source material, source revisions and task transformations.
- Distinguish an **original benchmark task**, an **original schema with an authored
  task**, and an **authored stress test**. For example, `D13` uses JSONSchemaBench
  schema `Github_trivial/o64859`, but its progress-record prompt was authored here;
  it is not an original JSONSchemaBench semantic task.
- mdonigian labels the examples above `synthetic_novel`. Benchmark provenance does
  not make those independently collected production workloads.
- Preserve task meaning when converting a whole-document instruction into the
  sequential wrapper. Audit embedded schemas/instructions to avoid duplicating
  them or retaining conflicting requests to output a whole document at every hole.
- Score supplied facts and required task decisions. Do not assume one reference
  document is a unique exact-match gold for an open-ended task. Freeze field-level
  assertions/rubrics before inspecting outputs; record ambiguity and review status.

## Proposed matrix and controls

Primary proposal: **24 tasks × 2 models × 4 systems × 1 seed = 192 attempts**.
Models: pinned Qwen3-8B and Mistral-7B-Instruct-v0.3, subject to pilot readiness.
Systems: unconstrained whole-document generation, XGrammar, llguidance, and our
sequential engine with mask mode 2. Proposed reasoning setting: off for all.

Mask proposal: eight tasks × two models × two additional modes (0 and 1) =
**32 extra attempts**, reusing primary mode-2 results only when every other
configuration field matches. **224 total** does not include cache/reasoning
ablations, additional seeds, alternate XGrammar ordering or JSONformer.

- Same model/tokenizer revisions, effective schema, task/source facts, sampling
  settings and hardware class. Report device and software versions.
- Interpret imported schemas under the selected Draft 2020-12 policy, retaining
  original dialect provenance. Give each method the same effective schema and
  validator semantics. This is reinterpretation, not legacy compatibility.
- Freeze XGrammar ordering policy; alternate ordering is separately reported,
  never choose the winning policy per task after seeing outcomes.
- Same aggregate answer-token allowance, counting all our holes and EOS tokens.
  Record reasoning allowance separately when enabled. Byte, numeric, recursion,
  context and wall-time limits must be explicit, including asymmetric mechanisms
  that cannot be made identical across systems. No hole-count cutoff.
- Whole-document and sequential prompts intentionally differ by architecture.
  This is not an identical-prompt causal comparison between architectures.
- JSONformer is an optional secondary supported-subset comparison if its maintained
  adapter is ready; it must not silently disappear from claimed baseline scope.

## Metrics and failure accounting

Primary: valid completed documents / **all requested tasks**, compilation
acceptance, completed candidate schema violations, semantic correctness and
semantic correctness conditional on schema validity. Preserve rejection, invalid
answer/document, context limit, token exhaustion, deadline/allocation censoring,
unsupported exact mask, backend error and internal invariant error separately.

**Fair validation:** retain each completed candidate before the independent final
validation gate; apply the same oracle to every method. Do not call suppression of
our invalid candidates a construction-safety advantage while counting baseline
candidates as violations. Never score a rejected or incomplete request as valid.

Performance: end-to-end and cached-artifact latency, paired latency on jointly
valid outputs with pair counts, valid completion versus elapsed time, model and
reasoning tokens, deterministic output bytes, hole count, peak context, reused
prefix tokens, compilation, mask preparation/application, prefill and decoding
costs. Host and GPU components may overlap; do not sum them as an exact wall-time
decomposition. Do not infer serving throughput from serial request latency.

Mask diagnostics: for temperature-scaled pre-mask, pre-top-k/top-p distribution
`p_t`, record `r_t = 1 - sum(p_t[v] for v in allowed_t)`. Primary diagnostic is
`sum_t r_t`, plus count, mean, maximum and blocked-argmax frequency. It is not a
sequence-invalidity probability. Full mode evaluates syntax and full masks on the
same valid prefixes; unmasked active-mask loss is zero. Report instrumentation
overhead and use diagnostics-off runs for production-style timing claims.

## Pilot, rollout and time budget

Proposed pilot: three tasks × four primary systems × one model. Verify task
provenance, exact conversation/token history, mask semantics, counters, raw
candidate capture, scoring and failure categories. Freeze a commit after fixes;
retain pilot failures and use a new cohort when configuration changes.

Only after observing runtime, request an explicitly authorized allocation and
size the main run. A previously discussed planning example used a **10-minute
operational attempt deadline**: 224 attempts would consume at most about 37.3
GPU-request hours, excluding loading, compilation and scheduling. Four GPUs would
mean about 9.3 hours of request execution under ideal balance, not an end-to-end
delivery guarantee. This deadline and four-node allocation are **proposals, not
approved launch parameters**. Censoring is not evidence of unsatisfiability or
permanent nontermination. With no operational bound, completion by morning cannot
be promised. If resources are constrained, prefer a smaller complete matched
matrix (e.g., 12 tasks × one model × four systems) over a mostly missing large one.

GPU raw artifacts remain remote until synced and verified locally. Analyze only
verified local artifacts. Pin separate attempt identities for protocol, masks,
reasoning, cache settings, instrumentation, budgets and implementation version.

## Historical evidence stays separate

The November 27 paired continuation study used an older interaction protocol.
The November 28 `vista-unlimited-concise-v1` study reruns selected prior failures
with old `concise-v1` prompts, without artificial reasoning/answer caps. It is ours
only, not a paired sequential comparison. Its output-byte/context limits remain.
Neither cohort measures the new sequential protocol or the reasoning/cache
factorial design above. Preserve their raw data and labels; do not pool them into
a single-version performance or success-rate claim.

## Decisions still required before launch

1. Freeze the 24 records, untouched-task strata/seed, and semantic scoring rules.
2. Select primary XGrammar order and exact model/library versions.
3. Set answer/reasoning/time/byte/numeric/recursion limits and budget fairness policy.
4. Implement and validate reasoning-on, controlled artifact-cache reuse,
   comparable baseline reasoning-off, and pre-validator candidate retention.
5. Choose the bounded subset for reasoning/cache ablations and additional seeds;
   these are not included in the proposed 224-attempt total.
6. Pass the pilot, then authorize node count, partition and runtime.

The finished paper should add broad CPU compilation coverage, untouched semantic
evaluation, cost breakdowns, ablations and scaling/failure analysis. The 24-task
study is an initial diagnostic and end-to-end sample, not a general superiority
claim over all cached schemas.

## Two-stage evaluation proposal (2026-11-28)

This proposal supersedes the earlier 24-task matrix as the recommended structure,
not as an already approved or frozen run manifest. The user wants an early
confidence test and publishable evidence by November 29 morning. Delivery is
conditional on instrumentation readiness, measured pilot cost and GPU availability.
No result direction is guaranteed, and this section does not launch GPU jobs.

### Stage 1: diagnostic confidence test

12 tasks, one pinned Qwen3-8B, four systems, one fixed sampling configuration:
48 attempts. Select six prior baseline failures (at least two successful-compilation
invalidity/incompletion cases), four original semantic tasks and two ordinary
controls. Audit the saved results before freezing the six diagnostic IDs; do not
assert failure from a task name alone. Semantic candidates: T01, T06, T12 and
B-kb_451_Normalized. Include stress-43 among diagnostics if its long-tail cost is
explicitly accepted; preserve the original schema/task and report censoring.

Use sequential mode 2, reasoning off for every system, no retries. Do not tune
against the eventual held-out main set. The first three tasks are an instrumentation
smoke test, then freeze the implementation and restart measured attempts under a
new cohort if anything changes. Report all 12 rows. A useful positive signal is
reproducible valid completion where baselines emit invalid documents or exhaust
resources, without sacrificing semantic requirements on contextual tasks. This
is a targeted diagnostic, not evidence of representative superiority or novelty.

### Stage 2: publishable evaluation package

1. CPU compilation audit of the available approximately 5,000-schema corpus:
   original/effective dialect, duplicate policy, acceptance, compile latency and
   explicit rejection reasons for all three compilers. Acceptance alone is not
   enforcement; report the accepted-set overlap.
2. Main end-to-end sample: proposed 60 previously untuned tasks, two models and
   four systems = 480 attempts. Target 40 original contextual tasks (Benchson,
   mdonigian and ExtractBench if full inputs/scoring are available), and 20
   schema-conformance tasks (JSONSchemaBench/SchemaBench). Freeze feature/size
   strata and seed before new outcomes. Audit exposure: if a task already informed
   tuning, label it development and replace by a genuinely untouched task or
   disclose that no held-out evaluation is available. No post-result replacement.
   Report benchmark families and semantic/witness tasks separately.
3. Retain the 12 diagnostic cases as a separate challenge panel, not pooled into
   the headline population estimate. Reuse Stage 1 measurements only for an
   identical commit, protocol, model and limits.
4. Focused ablations on six development tasks, one model: two extra mask modes,
   reasoning-on and artifact-reused versus primary = 24 additional
   attempts when primary controls match. Cache factors are independent; this
   reduced matrix estimates changes around the primary configuration, not their
   interactions. Reasoning-on/cache switches must first be implemented and tested.
5. Timing repeat subset: six tasks x four systems x two extra repeats = 48
   attempts, keeping cache conditions explicit. These are timing repeats, not
   independent semantic samples. If stochastic robustness is claimed, add seeds
   and report them separately. Use schema/task-clustered paired confidence
   intervals rather than treating multiple model runs as independent schemas.

Recommended primary baseline ordering is one frozen documented XGrammar policy;
report alternate ordering on the challenge panel if resources permit. JSONformer
is desirable as an architectural predecessor comparison on its supported subset,
not a substitute for the four-system main matrix. Novelty claims also require a
related-work comparison; experiments do not establish novelty by themselves.

### Resource sizing and scope reductions

Main matrix request cost = 480 * measured mean seconds / 3600 GPU-hours.
At 60/180/600 seconds per attempt this is 8/24/80 GPU-hours, or ideally 2/6/20
hours on four GPUs, excluding queueing, loading, CPU compilation and imbalance.
These are scenarios, not forecasts; stress-43 demonstrates why the mean/tail
must be measured. Stage 1 at a three-minute mean needs 2.4 GPU-hours, ideally
36 minutes on four GPUs, plus setup and queue. Stop adding ablations before
sacrificing a complete matched main matrix. A 40-task two-model fallback is 320
attempts; predeclare the reduction before examining outcomes. Record an external
operational deadline as censoring, not compiler rejection or nontermination.
No guarantee of morning delivery is possible with unbounded execution or queues.

### Paper presentation

Lead with (1) broad compiler coverage/rejection table, (2) stacked request outcomes
with rejection, invalid output, context/token/deadline failures and backend errors
separate, (3) valid-completion-versus-time curves plus paired valid-output latency,
(4) semantic quality on contextual tasks, and (5) ablation/cost table. Add two
concrete failure traces and threats to validity. Independent validation applies
to every completed pre-gate candidate. Zero observed invalid outputs is empirical
evidence, not a proof. A bounded failure guarantee is not guaranteed success.

Official DSN 2027 guidance: https://dsn2027-berlin.github.io/call-for-contributions/
asks for insight, originality, significance, correctness, potential impact and
reproducible experimental detail. This design is our recommendation, not a
conference-mandated sample size. Artifact and AI-assistance disclosure policies
must be checked when preparing the submission. Official dates list abstract
November 25 and paper December 2, 2026 AoE; confirm the abstract was registered.

## User correction: end-to-end coverage is primary (2026-11-28)

Supersedes the standalone CPU coverage study and the earlier hypothetical 40/20
allocation. Both proposed experiments exercise the whole system. Compilation
rejection is an outcome in the end-to-end denominator, never successful document
generation. Compilation timings may be collected within those attempts.

The concrete review selection is `review_selection.json`: 12 initial tasks,
60 main tasks spanning schema feature families, and three extra satisfiable
schemas expected to be rejected by our declared policy. Each links to an existing
full task/schema record; new authored feature/boundary records live in
`boundary_tasks.json`. The website exposes both selections, keyword paths,
original inputs, references and existing validity probes. Six authored tasks
cover gaps in the existing catalogs: positional tuples, propertyNames/property
counts, unevaluatedProperties on extension, dependentSchemas, finite recursive
static references, and exclusive decimal bounds/multipleOf. They replace six
redundant Kubernetes tasks; they are not claimed as upstream benchmark examples.

This is a review proposal, not a frozen runnable experiment. Existing catalogs
are development-exposed. Do not claim this main selection is held out, exhaustive,
or a representative random sample. Initial/main overlap is intentional and must
be disclosed. Final publication should distinguish original tasks, witness tasks,
authored feature tests and expected-rejection tests. Expected rejection is a
hypothesis based on declared policy, not a measurement of current implementation.

Two independent correctness axes are mandatory:
- Schema conformance: independent Draft 2020-12 validation of every completed
  candidate; report valid completed documents over all requests as well as the
  candidate violation rate. Rejections and resource failures remain separate.
- Semantic correctness: fidelity to the actual supplied task/source. Score even
  schema-invalid parseable candidates where the rubric permits; also report joint
  semantic-and-schema success. Missing/non-JSON outputs are task failures, not
  semantic successes. Witness-only tasks have semantics N/A, not a free pass.

Before any runs, freeze each task's prompt, schema hash, source evidence, semantic
assertions/tolerances, structural validation oracle and expected policy outcome.
Existing validity probes are prewritten tests but are NOT semantic scoring rules.
The nine new authored cases have explicit requested-value semantic rules. Most
upstream cases still need a task-specific semantic-rubric audit; a stored reference
must not silently become a whole-document exact-match gold. Do not launch the
proposed final experiment until that audit is complete. Do not modify tests after
observing outcomes without creating a new, separately reported cohort.

## CPU refusal-to-terminate feedback

The first implementation feedback test is the [CPU adversarial harness](../adversarial_feedback/README.md). It replaces learned token selection with seeded random nonterminating choices and tests runtime-forced valid completion using real vocabulary bytes and production masks. Report this separately from semantic/model evaluations.

## Task-cap compilation audit (2026-11-28)

Proposed task caps: stress-12/stress-26 600s; B-kb_451_Normalized 300s;
T06/T12/S10/control-19 180s; T01/S06/S07/S11/control-04 120s. Apply the same
cap per task across systems and reasoning/mask configurations. Local cold setup
was checked against these thresholds separately from generation. All 36 setup
attempts finished below their caps, but three of ours reject static certification
under larger production defaults. See [audit and readiness caveat](../../results/cpu_adversarial_feedback/experiment1-setup-audit.md).
Do not interpret fast rejection as successful compilation or claim full readiness
under these defaults. The earlier smaller CPU-test generation profile differs.

### Primary comparison stopping policy refinement (2026-11-28)

User decision: ordinary per-task wall-clock thresholds should be observation
checkpoints, not reasons to terminate otherwise progressing generation. Apply
this prospectively; preserve the original 144 and optimized 72 evaluations with
their actual deadlines and label follow-up measurements separately.

Inspect raw generated tokens/text before diagnosing a suspected loop. Preserve
escaped whitespace and repeated sequences in the results inspector. Repetition
is evidence of observed degeneration, not a mathematical proof of nontermination.
Any loop-based stopping rule must be explicit and identical across systems;
record its evidence and distinguish it from context exhaustion, operational
session limits, and successful completion. Do not silently call an unfinished
run schema-invalid. A missing completed document is not the JSON value `null`.

The completed optimized control-04 XGrammar evaluation emitted 3,178 tokens,
ending with 5,272 whitespace characters (1,054 full repetitions of two spaces,
carriage return, and two newlines), before its historical 120-second cutoff.
This is observed repetition, independently of that cutoff. The inspector exposes
raw and escaped per-call text. Changing stopping behavior in the runner remains
separate from this presentation fix and must be recorded in the follow-up cohort.
