# Implementation roadmap and development feedback loop

**Current status and remaining work:** see the [2026-11-26 roadmap](implementation_roadmap_20261126.md). The milestones below preserve historical context; their earlier counts and pending-session notes are not current readiness claims.

Date: 2026-11-25. Status: native compiler/runtime development and live GPU pilots are underway. See the [measured implementation checkpoint](implementation_checkpoint_20261125.md) for current constructors, pinned baseline comparisons, semantic failures, and the interactive workbench. Production serving integration and broader schema constructors remain pending. Persistent generator execution and workbench sessions are now implemented; see [the execution contract](persistent_runtime_execution.md). Abstract work is separate.

Current priority (2026-11-26): schema conformance and completion within declared
limits are the implementation gates. Report semantic quality separately; semantic
mistakes do not block this milestone. Track compiler rejection, incomplete/error
runs, and invalid completed documents separately so failures cannot inflate the
valid-completion rate. Preserve the independent validator and unchanged baselines.

The [supplemental authored demonstrations](semantic_end_to_end_tasks.md) cover extraction, policy-based choice, classification and explicit failure using scripted responses. It is supplementary, with schema derivatives labeled; no live semantic-quality claim is made.

The [verified v21 corpus checkpoint](../experiments/results/pilot_20261126_draft7/README.md)
accepts **19/19 original generation schemas** under explicit decimal limits,
returns all five designated compiler errors, and agrees with the independent
validator on all **77 instance probes** (22 valid reachable, 55 invalid blocked).
T04 now has checked Draft-07 compatibility and disjoint pattern dictionary
construction. This is fixture reachability, not learned-model completion or an
exhaustive proof. The complete frozen v21 conformance-only GPU run produced **19/19 valid
completions and 5/5 expected compiler errors**, without retries. The completed same-policy baseline comparison produced 19/19 valid generations
for plain decoding and both XGrammar configurations, and 11/19 for strict
llguidance. The frozen v24 rerun also achieved 19/19 valid generations and all
five expected errors; older source-grounded counts remain separate.

The local compiler now includes exact finite-conjunct filtering, required-tag
object alternatives, and [deterministic intersections](deterministic_intersections.md);
The checked [Draft-04 adapter](draft4_compatibility.md) additionally accepts the
original D15 GeoJSON schema. Single-choice/common-constraint intersections now
accept original D13 builder-progress records.
[Type-specific assertion handling](type_specific_assertions.md) preserves non-object
alternatives when `type` is absent.
[Finite string exclusions](finite_string_exclusions.md) and
[nonfinite matching arrays](nonfinite_matching_arrays.md) now support original D19
STAC. Supplemental compilation is now **19/25**. D17 is supported by
[bounded recursive generation](bounded_recursive_generation.md); D12 remains a blocked compatibility target.
Artifact v26 also supports [Draft-07 named identifiers](draft7_named_identifiers.md).
The compiler also supports annotation-only legacy formats and
[type-separated nested choices](type_separated_choices.md), including D14’s original
license definition. D14’s [integer wire handling](draft4_integer_wires.md) is now
implemented for its byte field; [Unicode wildcard/complement regex support](unicode_regex_generation.md)
now removes its remaining compilation blocker. [Pattern search](regex_search_semantics.md)
also supports unanchored and one-sided-anchored forms without runtime regex search. Static [reference siblings](reference_sibling_intersections.md) now use checked
intersection under Draft 2020-12 and retain legacy dialect behavior.
Artifact v27 combines a shared reference graph, typed reference AST nodes,
memoized bounded feasibility, and shared native procedure calls. Recursive limits
are configurable in the compiler API and workbench. The latest compiler regression passes all 360 tests. Targeted v28 native record
matching and invalid-answer tests pass under sanitizers; earlier matching-array
and regex sanitizer results remain recorded at their respective checkpoints.
OCaml tests pass; the preceding recursive-runtime checkpoint passed 14 sanitizer tests. The preceding v27 primary-corpus
checkpoint retained 19 compiled schemas, five expected errors, and agreement on
all 77 probes. These are CPU results, not new GPU completion results.
The next GPU comparison uses the unchanged primary 24 plus
[five original schemas and one extracted subschema with authored requests](v26_corpus_smoke/README.md),
including D17's nested installation report, D14's DataPackage extraction, and
D12's extracted record-matching array (30 total). The extracted case is not whole-D12 acceptance.
[The v28 CPU preflight](../experiments/results/pilot_20261126_v28_preflight/README.md)
passes all 30 prepared task dispositions: 25 compiled generation cases, five expected
compiler errors, and all 91 native fixture probes. These include one explicitly
extracted subschema; they are not GPU results or whole-D12 acceptance.
The frozen v25 persistent-runtime GPU run completed
19/19 valid generations and all five expected errors. It predates the later local
constructors and v27 runtime changes; those have CPU validation only.

[Constant matching predicates](constant_contains_normalization.md) now reduce
to length bounds during typed normalization, including nonfinite item domains.

Artifact v28 adds [required-field matching partitions](record_matching_partitions.md).
D12’s unchanged core_fields subschema now has native reachability evidence, but
its whole-schema legacy identifier blocker remains; no coverage increment is claimed.

The broader selected support policy is still unfinished. The [contract audit](compiler_contract_remaining.md)
records 11 explicit constructor gaps among 26 isolated policy probes, beyond the
passing frozen development cases. Supplemental coverage
still exposes reference-scope, legacy-dialect, recursive-intersection and
other constructor gaps. Passing the primary 24 tasks alone does not close those
implementation gates.

The v28 [manual workbench check](../experiments/results/pilot_20261126_workbench_v28/README.md)
verified the 30-task picker, explicit provenance, matching-field questions and a
complete three-record generation through the browser. The updated local workbench
is at http://127.0.0.1:8773 in manual mode; the model backend is unavailable.
All 36 focused prompt/workbench/record/comparison tests pass.

## Current priority: schema conformance

Per the user's November 26 clarification, schema conformance is the primary
implementation gate. Semantic accuracy remains a separately reported diagnostic
and does not block compiler completion. We still distinguish schema-valid success,
invalid-success defects, unsupported compilation, budget exhaustion and explicit
model abstention. A failed request is not counted as a conforming completion.
Further prompt tuning is deferred while constructor and native enforcement gaps
remain. Avoid unnecessary failures on feasible supported schemas within limits.

## Readiness: start without another feature-design round

We have enough architectural direction to implement. No further macro-level schema
choice is blocking the first slice. Follow the selected
[compiler support policy](compiler_support_policy.md),
[architecture](system_architecture.md), [hole contract](hole_prompt_templates.md),
and [serving/verification boundaries](serving_and_verification.md).

Remaining work is implementation work with explicit acceptance checks:

| Detail | Resolution point | Owner/action |
|---|---|---|
| Typed plan operations and versioned OCaml/C++ artifact | Stage 1 | Define the smallest operations needed for the first slice; golden cross-language fixtures |
| Budget units, exact numbers, Unicode/equality and serialization | Stage 1, extend before each relevant constructor | Specify and test semantics; do not hide limits or truncate alternatives |
| Per-domain completion construction and token-mask algorithms | Stages 2–6 | Implement and test exact local procedures; report unimplemented separately from out-of-scope |
| Serving adapter, tokenizer and model pin | Before stage 3 GPU pilot | Recommend SGLang first; C++ core stays independent of engine |
| Original semantic task packaging | Before the relevant model case activates | Preserve upstream prompts/source/targets; label missing or adapted data |

I can resolve these details during implementation/testing and record changes. Bring
back only changes affecting the supported fragment, guarantees, model/context access,
or substantial resource use—not every wire-format or buffer-layout decision.

## Fixed development tasks — corrected primary target

Use [benchmark-contract-tasks-v1](benchmark_contract_tasks/README.md): **24 original
benchmark tasks, 21 stress tests and three smoke tests**. These retain complete
unchanged schemas, original prompts/descriptions and references. Nineteen target
successful task completion; five target precise compile-time errors. Seventy-seven
valid/invalid instance probes exercise the original schemas.

This supersedes the 25-schema inventory as the primary end-to-end development target.
That inventory remains supplemental structural coverage. The authored semantic demos
remain small integration examples; they do not count toward the requested benchmark
task set. Task status is tracked independently of fixture/oracle validation.

The primary task manifest draws from Benchson and mdonigian, whose complete task
inputs are cached. Do not count other suites' schema-only entries as semantic tasks.
All five benchmark families remain final evaluation targets. The older D-number
references below identify supplemental structural cases; the new T-number manifest
is the main task completion checklist at every stage.

## Implementation phases and exit gates

| Stage | Build | Tests and development cases | Exit gate |
|---|---|---|---|
| 1. Contract and harness | Typed schema/plan/value representations; artifact format; loaders; exact result/error types; corpus task adapters; limit policy | Hash/schema-dialect checks, artifact round trips, expected unsupported/missing-reference cases as detection becomes available; freeze companion prompts | Replayable manifests with explicit oracle/dialect/format configuration; no silent input rewriting |
| 2. First complete CPU slice | OCaml lowering + C++ deterministic JSON emission; closed objects, constants, finite choices; then scalar strings/numbers needed by D01/D02; scripted hole filler | Synthetic exhaustive finite domains plus D01/D02 originals, valid/invalid response injection; serializer and atomic commits | Every finite valid alternative reachable; zero invalid successes; deterministic errors; originals pass once scalar constructors land |
| 3. First real model | SGLang adapter and C++ local masks; native final-answer/failure framing; simple arrays/nested objects | D01–D04 and D16 structural cases; token-by-token mask oracle; a short authorized GPU pilot | Correct outputs or diagnosed failures, correct reasoning/final separation, token budget/termination checks, no retries |
| 4. Structural decisions | Refs, disjoint key patterns, isolated conditionals, presence dependencies, supported union/conjunction lowering | D05–D08 and D13–D15; enumerate branch/presence combinations; tighten limits | All intended alternatives retained; guards follow JSON Schema semantics including absent controllers; no deferred general solver |
| 5. Collections and rich values | Exact uniqueness domains, supported matching predicates, record equality, quotas and incremental exclusions | D09–D12, D18–D20; synthetic active matching quotas; string escaping and exact decimal boundaries | Atomic item updates preserve length/match/capacity/budget invariants; D20 correctly rejected despite having witnesses |
| 6. Bounded recursion and consolidation | Recursive procedures, productive exits, complete development-suite integration | D17 and all remaining error cases; depth/size boundaries, cancellation and batch request isolation | All 24 primary tasks have their expected compile/task disposition and supplemental structural gates pass; semantic packaging gaps resolved or explicitly excluded from semantic claims |
| 7. Performance and broader evaluation | Profile compiler/runtime/model boundary; optimize measured bottlenecks; later vLLM adapter if useful | Same development suite and baseline matrix, then untouched-for-tuning broader samples | Correctness remains unchanged; improvements reproduce; broad runs begin only after explicit readiness review |

The phase numbers are dependency order, not calendar estimates. The finite synthetic
slice is smaller than any free-text original corpus task; do not claim D01/D02 pass
before their scalar construction and masks exist. Target GPU integration early enough
to expose serving costs, but only after the CPU protocol works. Individual constructors
can be optimized once correct without waiting for every schema feature to land.

## Unit and integration testing strategy

**Unit tests:** normalization equivalence, static reference scope, finite domains,
exact numeric equality, DFA transitions, decoded string lengths/escapes, presence
closure, branch truth, count/capacity updates, serializer escaping, typed prompt and
response codecs. Every constructor has documented preconditions and an invariant.

**Cross-component tests:** OCaml artifact → C++ loader → scripted decisions → JSON;
model/tokenizer → mask → accepted token → committed value; cancellation → request
cleanup; request/batch reordering → correct per-request mask state. No speculative
decoding in the first integration. Test out-of-domain and malformed responses even
when a correct constrained decoder should never produce them.

**Exact small-domain tests:** enumerate every semantic alternative and legal
transition, not just one witness. Compare valid output sets against an independent
validator; retain required fields and alternative layouts under tight limits. A
successful reference witness is insufficient evidence of alternative preservation.

**Failure classes:** (1) invalid or unsupported input, (2) no instance within limits,
(3) source lacks a compatible answer, (4) malformed model output or backend failure,
(5) internal invariant violation. Keep these distinct. Incorrect source abstention is
a semantic failure; invalid-success output is a correctness defect. Never count an
explicit error as successful JSON generation or as evidence of an unsatisfiable schema.

The companion scenarios in the suite document cover evidence missing, source/schema
conflict, answer outside limits, impossible generation caps and operational failure.
They are labeled authored derivatives, not additional original benchmark rows.

## Continuous feedback loop

1. Make one coherent constructor/adapter change with a targeted regression case.
2. Run relevant unit tests plus fast CPU integration; run the full activated CPU
   suite before merging a milestone. Nonactivated cases remain visibly pending.
3. When model behavior can change, run the activated live development cases with
   pinned prompts, model/tokenizer and seed schedule; compare with the prior build.
4. Classify every regression by compiler, masks/runtime, task packaging, model
   semantics or infrastructure. Fix the responsible layer, not the test expectation.
5. Save commit, configuration, raw traces, validator results and timing summaries.
   Repeat targeted checks, then the activated suite before promoting the change.

During active GPU development, run a cheap single-seed smoke pass after relevant
changes, then a three-seed checkpoint (proposed seeds 0/1/2) after a stable milestone.
Do not rerun costly model experiments for documentation-only changes. The suite is
for tuning, so its scores are development evidence—not held-out paper results.
Broader evaluation must use cases not tuned against and account for duplicate schemas
across benchmark families by content hash.

### Scorecard and promotion criteria

| Axis | Record | Rule |
|---|---|---|
| Structural correctness | Valid successes, invalid successes, invalid transitions | Zero invalid successes in activated tests; any one blocks promotion |
| Acceptance | Target-success compilation, expected errors, unexpected errors | Rejections cannot inflate generation quality; each expected error must have the right class |
| Completion | Valid completion / all eligible attempts, refusals, cap/timeouts, retries | Report every attempt; baseline retry count is zero |
| Semantic quality | Exact task checks where valid, task-specific scoring otherwise; false abstentions | No invented schema-valid answers; compare all systems on the same task evidence; report per-case failures |
| Alternative preservation | Exhaustive small-domain coverage and branch/field activation checks | No silently dropped alternatives or avoidance of difficult optional fields |
| Cost | AOT cold/warm time and memory; runtime CPU/mask time; model prefill/decode; tokens, latency, throughput | Optimize only after correctness for the affected slice; include failed-request costs |

Semantic correctness is not generally provable by a validator and exact reference
string equality is not always appropriate. Pin normalization rules and scorer versions;
manual adjudication or a judge must be reported. Small three-seed runs diagnose
regressions; they do not establish statistical significance or eliminate GPU
nondeterminism. Do not choose a universal semantic pass percentage before observing
the pilot; require the known deterministic fixture obligations to pass, investigate
semantic failures, and record an agreed quality gate before broad sweeps.

## Baseline comparison: continuous, but not wasteful

Compare **XGrammar, llguidance and JSONformer** at each meaningful milestone using
cached baseline results keyed by exact software/model/tokenizer/task/limit settings.
Rerun when those inputs change or a discrepancy requires investigation—not after
every unrelated edit. Existing old-version audits are evidence for selection, not
substitutes for the new pinned baseline run.

- First compare original-schema acceptance and offline valid/invalid witness probes.
  A compiler rejection and silent constraint weakening are different results.
- For live comparisons use the same model weights where supported, task/source,
  schema, dialect, format semantics and declared output limits. Record complete
  prompts and all calls. Our per-hole prompts necessarily differ from whole-document
  baseline prompts; that difference is part of the architecture under evaluation.
- Treat llguidance strict and relaxed modes as separate conditions. Never label a
  relaxed unsupported-key run as full schema enforcement.
- Add equivalent rewrites as separately named experiments after original-schema
  results; do not silently rewrite away unsupported features for any system.
- Run JSONformer in its supported execution environment. Its Hugging Face execution
  versus an SGLang-backed system confounds engine and architecture costs. Report that
  end-to-end comparison honestly; do not attribute the entire gap to our compiler.
- For isolated serving claims, compare under the same engine where the integrations
  permit, then ablate deterministic emission and prompt-only versus masked holes.
  Include prompt/context-processing overhead and failed work, not just decode tokens.
- Performance checkpoints use a pinned hardware/runtime setup, warmup, repeated
  measurements and separately reported cold compilation. Start with serial requests;
  then vary only concurrency to study batching across requests. Never add parallel
  holes within a document to the baseline silently.

## Limits of the selected set

Only D17 is flagged as needing a recursion construction certificate by the old audit;
that is an implementation target, not a reason to remove it. ExtractBench research
needs its original document and reference before semantic evaluation. SchemaBench
Escape needs its original task adapter using the saved verification contract and
special token. Structural fixtures for both remain useful now.

D18 is a deliberate inert-keyword trap: `minContains`/`maxContains` without `contains`
do nothing. Add the labeled synthetic active-quota unit fixture for the actual quota
constructor. D07 checks the analogous conditional-absence trap. These cases prevent
“reasonable-looking” schema rewrites from changing the standard's meaning.

## GPU handoff

No GPU is needed to start stages 1–2. Before stage 3 I will propose a specific model,
precision, GPU/memory requirement, hourly price, runtime and estimated cost. The user
must authorize that specific billed RunPod session before provisioning or starting
it. Use the maintained lifecycle guard; keep it enabled, retrieve artifacts and stop
the approved session when done. Providing a GPU later does not authorize unlimited
runs now. No GPU or container publishing action is part of this roadmap task.

A short pilot precedes the checkpoint suite; broad sweeps follow stage-7 readiness,
not merely a successful smoke run. If the selected model or task data cannot fit the
available hardware/context, propose a documented adjustment rather than silently
truncating evidence or changing the semantic task.

## First GPU pilot handoff

The engine-neutral logit adapter and unscripted provider driver have CPU tests. The SGLang hook is source-inspected but not run on CUDA. Follow [gpu_pilot.md](gpu_pilot.md) for the first bounded live-model check on T03; broader feature implementation and the remaining 19 tasks are not marked complete.
