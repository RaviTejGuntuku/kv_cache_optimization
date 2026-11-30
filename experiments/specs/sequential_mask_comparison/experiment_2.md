# Experiment 2: paper evaluation on 60 substantive tasks

2026-11-30: the user is now reviewing the [new feature-focused60 configuration](../feature_coverage60_candidate/experiment_2.md).
The targeted60, sampling and model settings below describe the earlier design;
retain them as history rather than using them for the proposed new study.

Updated 2026-11-29. Authoritative design; supersedes experiment2.md and older
Experiment2 matrices in experiment.md. This document does not launch GPU jobs.
Platform: TACC. Scope: all four original models. Stage execution with Qwen3-8B first, then
complete the same matrix for the other three models. Experiment3's44 witness tasks remain a separate study.

## Research questions

1. Do systems complete documents that conform to the effective schema?
2. Are those documents faithful to the task and source context?
3. What latency, compilation and model-work costs buy that reliability?
4. Do focused holes reduce intervention by masks and observed degeneration?

Reliability at higher latency is a legitimate result. Do not presume superiority.
Mask conflicts and loops are observational evidence, not proof that masks cause
nontermination. This experiment evaluates semantic tasks, not witness generation.

## Revised targeted 60-task cohort (2026-11-29)

Use `review_selection.json['final']`, now referencing
`experiments/specs/targeted_semantic60/tasks.json`. This replaces the active paper
selection; `original_final` and `targeted_semantic60/original_review_selection.json`
preserve the previous cohort. The new suite has 46 mdonigian extraction tasks and
14 Benchson create-by-description tasks, with 60 distinct schemas. It retains 45
original schemas and introduces 15. All prompts, schemas and references are
unchanged upstream data; no witness or authored tasks were added.

Strata: 20 performance opportunities, 25 rich-constraint tasks, 15 extraction
controls. Performance candidates rank reference-path deterministic serialization
characters per estimated decision, with at most 12 estimated decisions and four
per upstream category/family. These are sampling choices, not compiler limits.
The proxy is not tokenization, actual hole count, reachability proof, or predicted
latency. It does not establish that 20 tasks will win. See the reproducible builder,
selection audit, source snapshots and README in `targeted_semantic60`.

Inspector: http://127.0.0.1:8771/experiment-inspector?experiment=final
Original: http://127.0.0.1:8771/experiment-inspector?experiment=original_final

Disclose prior development exposure and structural targeting. This is not random
sampling or a wholly held-out suite. Retain every selected result even if it fails
or loses. Semantic scoring rubrics must still be frozen before the paper run.

## Primary matrix and knobs

| Dimension | Primary setting |
|---|---|
| Models | Qwen3-8B, Qwen3-14B, Mistral-7B-Instruct-v0.3, Mistral-Small-24B-Instruct-2501; pin original revisions |
| Configurations | Ours mask2; XGrammar any_order=False; llguidance; unconstrained |
| Reasoning | OFF for all models; no requested scratchpad; native Qwen thinking disabled |
| Sampling | seed0, temperature0.6, top_p0.95, top_k20, min_p disabled |
| Retries / repair | No automatic retries or repair; separately versioned budget-extension follow-ups only after trace review |
| Compilation | Cold and warm-artifact conditions; XGrammar one thread |
| KV reuse | No cross-document KV reuse, including warm-artifact trials; enabled within a document |
| Platform | TACC, same GPU type and resource allocation across configurations |
| Primary size | 60 tasks x4 models x4 configurations x2 cache conditions =1,920 scheduled evaluations at seed0 |

All four models are required. The first480 paired cold/resident evaluations on
Qwen3-8B are an intermediate milestone, not the final scope. Extra seeds are staged
as described below; paired cache conditions are not independent reliability trials.
Pin model, tokenizer, dtype, attention backend, decoder versions, compiler/runtime
commit, CPU allocation and validation packages. One active evaluation per GPU;
if sharded, balance systems/tasks across identical nodes and retain shard identity.
Use a deterministic balanced system order to reduce drift. Record model loading
separately; exclude shared model loading from per-task latency.

Use XGrammar any_order=False, strict_mode=False and max_threads=1. The ordered
variant is the conservative baseline choice: the pinned any_order=True interface
documents weaker enforcement of required-key presence and duplicate-key exclusion.
The 12-task study retains both variants as a diagnostic. Freeze the paper baseline
before paper outputs are inspected; never choose a different variant per task. llguidance uses lenient=False, coerce_one_of=False. Pin versions after
checking that the named options exist. Never relax a backend after rejection.

All systems receive the same task/source facts. Baselines receive the full schema
and whole-document request; ours uses its compiled sequential hole questions.
Save exact prompts. All systems use direct-answer instructions. Remove requests to reason from
baseline prompts and disable native thinking for Qwen. Mistral has no native
thinking switch: no separate reasoning turn is requested. Model-generated prose
still counts as output; reasoning off does not assert absence of internal reasoning.

## Semantic validity: separate from schema validity

A document can conform perfectly and still contain invented or incorrect facts.
Score schema validity independently of semantic correctness. Use a strict JSON
parser with duplicate-key detection, then a pinned independent JSON Schema
validator. Freeze identical Draft2020-12 effective-schema interpretation and format
assertion/annotation policy across configurations; save original/effective schemas
and any transformation diff. If one enclosing Markdown fence is normalized, use
the same rule for everyone and report framing separately. No other repair.

Before launch, provide a scoring manifest for EACH of the60 tasks:
- task/source hashes, reference provenance, rubric ID/version;
- required facts or instructions, extraction paths and expected values;
- permitted normalizations (e.g. timestamp equivalence, unit conversion, allowed
  paraphrase) and list-order semantics, only when warranted by the task;
- required versus optional information, prohibited fabricated facts, and any
  explicitly acceptable generated content or alternative answer;
- field-level scoring and the criterion for task-level semantic PASS;
- an explicit unsupported/ambiguous-evidence or abstention policy where relevant.

Prefer upstream executable semantic scorers when available and suitable; record
which scoring is upstream versus ours. For mdonigian extraction, compare required
source facts using declared normalization; penalize hallucinated factual fields.
For Benchson create-by-description, score the described requirements and allow
multiple valid realizations. Do not require byte-for-byte reference equality when
alternatives are valid, and do not mistake schema checks for semantic checks.

Use deterministic checks for objective facts. For genuinely qualitative checks,
freeze a source-grounded rubric and blinded human adjudication (or a pinned judge
with blinded ordering plus manual audit). Record disagreements and scoring
uncertainty. Never let an unfrozen model judge silently define semantic truth.

Execution and scoring are separate axes:
- Semantic PASS/FAIL applies to interpretable completed documents, even when the
  independent schema check fails, where their content remains interpretable.
- Missing/unparseable documents are semantic UNASSESSABLE, never semantic PASS.
- Missing or unresolved rubrics are SCORING_PENDING, not evidence of correctness.
- Correct abstention on a task that requires it is separately credited; it is not
  mislabeled as generation of a valid document.

Primary denominators are all60 tasks per configuration: schema-valid completion;
semantic pass; and joint success (completed + schema-valid + semantic PASS).
Unassessable outputs do not count as success. Also report conditional semantic
accuracy among scorable completed documents, with its explicit denominator and
unassessable/pending counts. Field-level partial credit is secondary; do not hide
an invented critical fact behind a high mean. Macro-average by task before pooling
large extraction records so schemas with many fields do not dominate.

Readiness gap: implementation/semantic_scoring.py currently contains development
rubrics for selected tasks, not an official or complete scorer for this60-task
cohort. All60 scoring contracts must be reviewed/frozen before calling this a
paper-ready semantic evaluation. Output generation can be saved independently,
but no complete semantic accuracy claim is allowed with pending rubrics.

## Outcomes, latency and work

Report disjoint execution outcomes: valid completed document; invalid JSON/framing;
schema-invalid completed document; compiler rejection; preparation failure; runtime
failure; local allowance exhaustion; context exhaustion; observed degeneration;
operational censor; pending. Add semantic labels separately.

Measure end-to-end time from schema/task preparation through final validation,
including every model call, prefill and decode, compiler/link/load and matcher
initialization. Record mask compute/apply, deterministic runtime and instrumentation
cost where measurable; overlapping timers must not be summed as independent work.
Record prompt/prefill tokens, reasoning tokens, answer tokens, model calls, output
bytes, peak context and memory. Attribution of output to deterministic/runtime
versus model must be recorded from provenance, not inferred from punctuation.

Show valid-completion and joint-success curves versus time, all60 denominator;
per-task paired latency on jointly successful cases alongside all-task costs and
failures. Never interpret censoring time as completion latency. Use paired task
comparisons and disclose the number of seeds; do not treat tokens or fields as independent
replicates or infer stochastic confidence intervals from one generation.

## Explanatory mask and degeneration measurements

Record live for ours mask2, XGrammar and llguidance:

| Per-token diagnostic | Interpretation |
|---|---|
| Removed probability mass | How strongly the effective mask conflicts with model preferences |
| Pre-mask argmax and whether blocked | Frequency of forced departure from its favorite token |
| Selected token ID and pre-mask probability/rank | How far selection departs from preferred continuations |
| Allowed-token count; EOS allowed and its pre-mask probability | Whether completion is prohibited or merely disfavored |
| Whitespace probability before/after masking | Whether the mask concentrates probability on whitespace |
| Hole kind/path, phase and effective restrictions | Which decisions drive intervention |
| Repeated suffixes, repeated keys and longest whitespace run | Observable degeneration and its onset |

Define p_t=softmax(logits/temperature) before masks and top-k/top-p filtering;
removed_mass_t=sum(p_t[v] for tokens v prohibited by the effective mask).
Measure the actual combined mask, including termination/completion controls.
For ours, distinguish syntax/value restrictions from budget-completion controls
where instrumentation can isolate them. Collect reasoning and final phases
separately: unmasked reasoning has zero mask removal, not evidence that the final
mask is permissive. Unconstrained generation is the zero-mask reference.

Retain ordered tokens/text, finish reasons and pinned mask configuration. Exact
masks may be compressed/deduplicated or reconstructed with the pinned backend;
label reconstructions. Probability mass must be captured live; it cannot be
reconstructed from sampled tokens alone. Full-vocabulary logits need not be saved.

Summaries: mean, median, p95, cumulative mass, fractions above0.5/0.9,
blocked-argmax frequency, and per-task/per-hole traces. Show trajectories around
observed repetition onset, including EOS availability. The sum of removed mass
is NOT document failure probability. Prompts/prefixes differ, so cross-system mass
is a system-level diagnostic, not a matched-prefix causal experiment. Less removed
mass does not by itself establish semantic quality, mask correctness or fewer loops.

Live instrumentation has cost. Report instrumented latency honestly. Use a small
prespecified paired instrumentation-off calibration to quantify overhead, preserve
it as a distinct cohort, and do not subtract guessed overhead from timings.

## Per-schema budgets, stopping and reviewed follow-ups

Freeze an explicit budget table keyed by task/schema before the full run. Use the
same wall-time allowance for a given task across systems and cold/warm conditions;
record model context and effective local allowances separately. Reasoning is off.
Start from the user's five-minute (300s) ceiling. Review each source/schema's input
length, required output size, array bounds, string lengths and number of holes;
use the genuine pilot to identify plausible completion needs and leave documented
headroom. Do not assume a large schema must need a large output. If a task cannot
reasonably fit300s, explicitly document a prospective budget exception instead of
quietly raising only one method's limit. Compilation is separately timed: no
arbitrary plan-size or compile-time rejection threshold. Operational job expiry
is distinct from generation cutoff.

Preserve raw outputs/tokens at cutoff. After sync, classify review disposition:
- Clear repetitive degeneration: do not rerun just to wait longer.
- Useful ongoing progress without convincing degeneration: eligible for a
  documented longer-budget follow-up, with exact reason and additional allowance.
- Ambiguous evidence: retain unresolved classification; do not call it a loop.

No automatic retries or repair. Follow-ups preserve initial results, configuration,
seed, source and schema, changing only documented budgets where feasible. Label
restart versus true continuation and never select the best of several generations.
Show primary and follow-up outcomes side by side. Report total resources spent,
including the first run if a follow-up restarts. Predetermine the review criteria
and apply them equally to every system, including ours. No silent source truncation.

Implement and test a shared early-degeneration detector before the pilot. A
candidate is >=1,024 tokens of exact short-period repetition with no non-whitespace
progress; review against legitimate whitespace-containing strings before adopting.
An observed-degeneration stop is not proof of infinite nontermination. Save evidence.

## Compile once, generate many: separate reuse study

Real use reuses the same schema with different source documents. Measure cold
first-request, warm subsequent-request and amortized end-to-end time including
initial compilation; cache-hit counts, retained bytes, artifact load and fresh
matcher/runtime initialization. Keep KV reuse policy fixed; no KV-off ablation.

Give all constrained systems their supported reuse mechanisms. Ours reuses plans
and compatible mask assets. XGrammar reuses compiled grammar/cache with fresh
matchers and separate keys for ordering settings. Verify pinned llguidance's
compiled-state clone/reset/reuse facilities; caching only a grammar string must
not be advertised as eliminating parser compilation. Report actual reuse level.
Cache keys include effective schema/references, compiler/version/options/limits,
prompt-relevant descriptions and tokenizer identity for token-aware assets.
Never cache answers or leak prior source context across tasks.

The mandatory controlled reuse comparison does NOT require new task sourcing:
for each of the60 tasks, run one cold and one warm-artifact evaluation with the same
source, schema, prompt policy and seed but a fresh model conversation/KV state.
This isolates artifact reuse; it is not a retry after failure and not an independent
reliability replicate. Rerun normal successful generations to measure warm latency.
Never rerun known-degenerate cases merely for a warm timing: measure their artifact
setup separately, mark warm generation not rerun, and do not fabricate warm latency.
Record this distinction in counts (1,920 is the maximum seed0 scheduled matrix, not
a promise of1,920 independent documents). For unconstrained decoding, a fresh repeat
is a no-artifact control. Keep backend/model/tokenizer service state comparable;
only reusable schema assets differ. For compiler rejections, distinguish cached
negative results from successful compiled artifacts and report refusal latency.

Report cold compile, retained artifact footprint, warm lookup/load plus fresh
matcher initialization, generation/postprocessing, and E2E separately. ForN uses,
show measured/amortized cost C_compile/N + C_lookup_init + C_generation, identifying
this as an estimate when extrapolating beyond measuredN. Compilation may already
be amortized by baselines; a warm advantage is a hypothesis, not established fact.

A stronger distinct-context reuse extension still needs sourcing: current60 use60
exact schemas. Target upstream tasks sharing identical schemas; do not invent
contexts or collapse non-equivalent schemas. The paired same-task experiment
supports a cache mechanism claim; it does not by itself establish performance on
new contexts under the same schema. Caching semantics must be verified for each
pinned backend before launch, especially llguidance compiled parser reuse.

## Exact phase boundaries and disk measurements

Shared model load and backend tokenizer preprocessing are measured once, outside
per-document timers. Record each backend's tokenizer cost; do not charge it once
per schema to one system but once per model to another.

| Phase | Boundary / contents |
|---|---|
| Schema preparation | Schema translation/compilation through reusable artifact ready; ours includes certification and tokenizer linking; XGrammar builds CompiledGrammar; llguidance initializes a pristine matcher |
| Resident request, primary | Start before fresh runtime/matcher creation; stop on completed generation or failure |
| Generation | Start after fresh document generator is ready, before constructing/tokenizing the prompt; includes all prefill, decoding, hole handoffs, masks and deterministic runtime |
| Validation | Independent JSON/schema validation after generation; semantic scoring separately |
| Disk-loaded setup, secondary | Open/read, integrity/compatibility checks, deserialize/import tables and create fresh document state |
| Serialization, secondary | Saving the prepared artifact; report separately from preparation |

Report validated end-to-end latency as well as generation completion latency. Nested
wall timers overlap: do not sum model/mask/runtime measurements as though disjoint.
Any lazy backend work during generation stays charged to generation. Do not warm
schema-specific masks with an unreported generation before measurements.

Cold cache OFF: use fresh schema preparation state, avoiding prior schema caches;
then initialize and generate. Resident cache ON: retain prepared artifacts with
fresh per-document runtime/matcher and fresh model KV. XGrammar retains compiled
grammars; llguidance clones its pristine initialized matcher; ours retains its plan
and sealed linked tables. No matcher advancement or previous answers carry over.
Instrument cache hits/misses and explicit rebuilds; cached rejections are separate.

Disk is a secondary setup study, not a third full four-model GPU matrix initially.
Measure ours and XGrammar serialized artifacts on all accepted schema/model pairs,
reporting bytes and load/init time. Pin OS-cache conditions (normally warm OS cache,
empty application cache); do not claim physical cold disk latency. llguidance's
pinned Python API has no equivalent public compiled-parser serialization: mark that
cell unavailable, or separately label grammar reload plus parser initialization.
Never substitute that measurement silently for compiled artifact loading.

Verify representative actual disk-loaded executions and fixed-prefix equivalence.
A sum of measured disk setup and resident generation is a projection, not a measured
disk end-to-end result. Report in-memory footprint/peak RSS and GPU peak memory when
available; saved bytes do not equal resident bytes.

## Artifact memory and cache capacity

Memory is a required result, not just optional profiling:

- Disk artifact bytes, uncompressed logical bytes if compression is used, and any
  private materialized runtime-plan bytes. Count the complete reusable representation.
- Retained schema-specific CPU memory after preparation/load, including child native
  mask services. Separately report shared tokenizer/backend memory and baseline
  process overhead. Record native backend-reported artifact bytes where available;
  do not equate them with whole-process resident memory.
- Peak CPU memory during preparation, serialization, load and per-document execution.
  Temporary JSON/table copies count even when the final artifact is small.
- GPU memory: model-resident baseline and incremental per-document peak, separating
  KV/activation work from artifact/mask buffers where attribution is available.

For CPU attribution, use isolated per-schema workers after shared tokenizer setup;
measure before/after retained USS/PSS where supported, plus process-tree peak RSS.
Record the metric, sampling interval and baseline explicitly. Summed RSS can double
count shared pages; use PSS for process-tree totals on Linux when available. An RSS
increment is an estimate affected by allocator retention, not exact object size.
Record short-lived-peak sampling limitations; exact native counters complement it.
Do not call Python tracemalloc alone complete: C++ tables live outside its scope.

Report per-schema distributions and preparation/loading peaks for all systems.
Resident cache memory may include tokenizer data duplicated across handles; disclose
that real implementation cost rather than subtracting it away. Project cache
capacity from retained bytes only with explicit assumptions about sharing/eviction;
no claim of a production cache hit rate from this 60-unique-schema corpus.

## Repetitions: separate output variability from timing noise

Recommended staging under the deadline:

1. Seed0: full cold/resident matrix, 1,920 scheduled evaluations. Preserve paired
   schema, input, sampling seed and prompt policy across cache conditions.
2. If resources permit, seeds1 and2 for the resident matrix only: 960 evaluations
   each, bringing the planned maximum to3,840. These give three independent seeded
   generations per task/model/system for output variability. They are not retries
   and all outcomes remain visible, even if seed0 failed.
3. Do not repeat confirmed-degenerate cells solely to collect timing. Prespecified
   independent-seed trials and reviewed budget extensions are different from
   automatic recovery retries; disclose any omitted seed cells and denominator.

Three seeds is a pragmatic minimum for observing sampling variability, not a proof
of reliability or sufficient evidence for rare-failure bounds. If only seed0 fits,
report that limitation and avoid claims about stochastic reliability. Do not count
cold and resident copies of the same seed as two independent semantic samples.

For timing stability, repeated seeds also vary output length. If timing noise is a
material concern, add three same-seed repetitions on a small prespecified balanced
subset, with fixed artifacts and fresh document KV. Disclose that subset and treat
these as timing repeats, not extra independent correctness evidence. Expand only
if pilot variability warrants it; no blanket threefold cold-generation repeat.

Use per-task pairing; macro-average task outcomes, then report per model. Confidence
intervals resample tasks with all their seeds/configurations together (clustered
paired bootstrap), not tokens or fields. Report per-task values and medians/p90,
not only aggregate means. With this targeted corpus, intervals describe variation
within this study and do not imply representative coverage of all real schemas.

## Knobs and staging

Fixed primary: reasoning OFF; four models; ours mask2; XGrammar ordered; cold versus warm artifacts; no cross-document KV reuse; one seed; all60
tasks. No loop retests. Trace-justified budget extensions are distinct follow-ups.

Optional: ours masks0/1 on a frozen subset; additional seeds; instrumentation-off
timing calibration; distinct-context reuse extension. Reasoning-on is not part of
this experiment. Within-schema parallel compilation remains future work.

1. Freeze schemas,60 semantic rubrics, versions, per-schema budget table, stopping
   policy and16-cell cold pilot selection (four tasks xfour configurations).
2. Validate scorer positives/negatives, instrumentation and cache equivalence.
   Run paired warm pilots with fresh KV, preserving their identities.
3. Complete Qwen3-8B cold/warm, then the same comparison for three other models.
   Valid unchanged-protocol pilot cells count toward the full matrix. New behavioral
   fixes create new cohorts; never silently overwrite earlier results.
4. Sync raw data to the Mac, review cutoff traces and publish original results.
   Only useful-progress budget cases qualify for separately recorded follow-ups.
5. Publish schema/semantic/joint-success results, per-task timing decomposition,
   cold/warm cost curves, mask/degeneration diagnostics and all exclusions.

No firm overnight completion estimate until genuine pilots measure throughput and
long tails. Request TACC allocations with explicit node count, partition and
walltime under user authorization. Record job IDs, hardware and total costs.

The CPU refusal-to-terminate harness remains separate: see
../adversarial_feedback/README.md. It tests runtime completion behavior with an
uncooperative selector; it cannot assess semantic correctness.

## Prepared-artifact contract

See ../../../docs/prepared_schema_reuse.md for cold, disk-loaded and memory-resident
execution definitions, baseline parity and acceptance checks. Ours now has CPU-tested
resident and serialized prepared-table APIs. The separate 12-task integration study
validates their measurement path before this larger study.
Do not label a plan-only disk load as fully prepared-artifact reuse. The headline
candidate is reliable warm end-to-end generation, with cold and amortized costs
shown alongside it; no performance advantage is assumed before measurement.


## Targeted performance mix — requested 2026-11-29

The user requests revising the 60-task mix to include a substantial stratum where
our architecture is expected to improve latency. Preserve the original final IDs
and their results. The replacement manifest is now selected in `targeted_semantic60/tasks.json`; semantic scoring remains pending.

Target mix: 20 tasks with high potential to avoid model work (33%), 25 rich
constraint/extraction tasks, and 15 ordinary extraction controls. These are
mutually exclusive sampling strata, not promised outcome counts. The desired
25–40% win rate is a research objective, not a stopping or exclusion criterion.

Performance candidates should be unchanged upstream semantic tasks, selected
using schema and reference structure before new generation measurements:
- fixed output subtrees or long singleton-enum/constant values;
- short semantic choices that determine substantial output structure;
- few model-dependent values relative to deterministic serialization work.
Record whether fields are actually required/reachable; do not count constants
inside if-predicates as emitted constants. Reference-based estimates are workload
proxies, never prompt information or proof of runtime behavior. Enumerated values
with many individually prompted fields are not automatically favorable.

Audit and record per candidate: upstream ID/revision, unchanged input/schema/reference
hashes, deterministic-output estimate, model-dependent decision estimate, family,
prior development exposure, and selection rationale. Use diversity across schema
families; if insufficient genuine upstream examples qualify, report the shortage
rather than duplicate tasks, alter schemas, or add witness tasks silently.

Freeze the revised IDs, metrics, baseline configuration, scoring rules and seeds
before the new GPU study. Report every selected outcome including unfavorable
latencies, rejections and failures. Label the aggregate a targeted workload;
stratum-specific results and the original cohort remain visible. No claim of
representative corpus-wide speedup. S11 remains a separate authored mechanism test.

Primary performance endpoint is time to completed output, excluding independent
benchmark validation; report validation separately. Compare cold and resident
artifacts, with fresh KV per document. A performance win requires a schema-valid
and semantically correct result; report schema-valid timing separately where
semantic scoring is unresolved. Repeat measurements before claiming small wins.
Plot speedup versus avoided generated tokens, hole count and deterministic-output
fraction, plus phase time breakdowns and valid-completion-by-time curves. Observed
associations motivate a mechanism study, not a causal proof.
