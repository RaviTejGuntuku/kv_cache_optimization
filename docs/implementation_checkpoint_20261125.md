# Implementation checkpoint — November 25, 2026

Implementation is **not finished**. This checkpoint distinguishes implemented constructors, original task coverage, and learned semantic quality.

## Latest checkpoint (November 26)

The current artifact is `value-plan-v20`. Numeric profiles now apply to unrestricted
numeric descendants as well as declared numeric fields; all 193 regression tests
pass. Subsequent fixture and completion-policy work passed a full 197-test run.
All 75 executable original instance probes agree with their expected validity
(21 valid reachable, 54 invalid blocked); T04 remains outside execution. A separately
labeled conformance-only GPU policy pilot is queued. The preceding v19 change
introduced native unrestricted JSON structure. Unrestricted JSON is now constructed
through native type/container/scalar decisions with an explicit 128-level
unconstrained-container nesting limit; the full v19 suite passed 192 tests.
A nested mixed-type document also passed the workbench HTTP handoff.
The preceding v18 change introduced native key construction. Native open-object key holes exclude declared
and previously emitted keys before generation; the engine writes field structure.
The full v18 regression suite passed 189 tests. The workbench at port 8772 was
restarted and its explicit key/value HTTP handoff verified. Exact numeric-profile, numeric/string/closed-record uniqueness
and regular-language constructors are implemented; 18/19 original generation
schemas compile and their unchanged references replay through the native runtime.
The earlier v17 regression run passed 183 tests, followed by a focused exact-mask adapter test.
Live numeric and whole-record uniqueness comparisons are queued; these local
checks are not live-model completion results. T04 still needs legacy dialect and
dynamic pattern-key support. The
[fresh concise-interface run](../experiments/results/pilot_20261126_original_checkpoint/README.md)
completed 11/19 with schema-valid output and matched all five expected compiler
failures. It still has semantic failures and is not correctness-complete. The
fresh four-baseline comparison is complete: plain and both XGrammar configurations
finished 19/19; strict llguidance finished 11/19. No completed output was invalid.
The newer uniqueness and open-key GPU pilots remain pending. The older measurements below are
retained as historical checkpoints, not current compiler coverage.

## Historical full comparison

The [24 original tasks](benchmark_contract_tasks/README.md) contain 19 generation targets and five expected compile errors; 21 are stress cases. Their schemas/prompts remain unchanged. The 77 companion instance probes are authored contract probes, not additional original benchmark tasks.

The completed **Qwen3-8B, reasoning-off** comparison used the same model revision, original task context, greedy decoding, and 2,048 generated-token document limit for every system. It used XGrammar **0.2.8** and llguidance **1.9.1**, not an assertion about the latest releases. All raw measurements were synced from RunPod before analysis.

| System | Valid JSON satisfying its original schema / 19 targets | Invalid completed documents | No completed document |
|---|---:|---:|---:|
| Our local value masks | 4 | 0 | 15 |
| Our unmasked holes | 4 | 0 | 15 |
| XGrammar, fixed key order | 19 | 0 | 0 |
| llguidance, strict translation | 11 | 0 | 8 |

[Derived summary](benchmark_contract_tasks/live_8b_summary.json) · [unchanged raw run](../experiments/results/pilot_20261125_implementation/development-24-8b-v2.json).

Our compiler accepted five generation targets; T02's model answer repeated a declared key in the extra-fields hole and the runtime rejected it. Fourteen generation targets remain blocked by missing constructors/dialect support. All five designated compile-rejection targets now return the expected codes. Those rejections are **not** five additional generation wins; the unsupported-profile cases are not expected to be rejected by the baselines.

Custom semantic checks cover only T01, T03, T06 and T07. The reasoning-off run passes 2/4 for our masked and unmasked conditions, 2/4 for XGrammar, and 1/4 for strict llguidance. These are **not official upstream benchmark scores**. Calendar scoring checks the supplied local clock time, leaving added timezone information unscored. Original raw exact-reference diagnostics are retained; the derived summary corrects that overstrict comparison.

Failures in the full reasoning-off run (see follow-up diagnostics below):

- **T03:** our 8B output gets the three IDs and scores in source order, but omits the supplied `member` role. Other prompt renderers either omit facts or invent a role for the third user.
- **T07:** the source confirms spores and says a count was estimated, but never supplies the count. The model invents one. Explicit failure masks make abstention representable; they do not make the model's factual judgment reliable. This grounding-policy check is separate from the original schema-conformance target.
- **T02:** unconstrained extra-object syntax can still produce a declared-key collision. The engine returns failure rather than publishing invalid JSON.

A separate evidence-classification gate is experimental and disabled by default. Its first reasoning-off trial caused a false abstention on T03 and did not fix T07. All preliminary model calls are recorded; there are no hidden retries. Reasoning and alternative prompt interfaces remain measured parameters, not guarantees.

## Implemented constructor additions

Current artifact version: **`value-plan-v10`**.

- Nullable type unions; finite exclusions and a forbidden named field.
- Required undeclared open-object keys; unrestricted JSON values with exact numeric lexemes and nested duplicate-key rejection.
- Acyclic document-local JSON Pointer references. Anchors, encoded fragments, nested resources, assertion siblings, and recursive productivity remain pending.
- Isolated `anyOf`, disjoint-type `oneOf`, and exact finite-domain `anyOf`/`oneOf`/`allOf`. Same-instance composition is rejected, including composition exposed by reference expansion. Independent nested decisions remain allowed.
- `uniqueItems` over finite string/Boolean/null domains. The compiler checks distinct capacity; generation retains every feasible ordering and reserves the cheapest **distinct** suffix, not repeated copies of one cheap value.
- Native integer masks, explicit failure-frame alternatives, structural preflight, and selected policy rejections before constructor lowering.

These additions do not imply full support for the intended feature policy. Numeric assertions, regular-expression constructors, disjoint dynamic keys, general deterministic conjunction merging, general matching-item constraints, broader uniqueness, and productive recursion remain significant work.

## Runtime and UI

The workbench serves the actual compiler and generator at `http://127.0.0.1:8772`. It supports manual answers and an optional SSH-tunneled model backend, shows prompts and committed state, exposes reasoning/masking toggles, and keeps references out of model inputs. A session has explicit output-byte and total-model-token limits; malformed answers, exhausted limits, and backend failures terminate it. Concurrent responses cannot bypass the current decision.

```sh
.venv-structured-gen/bin/python -m implementation.workbench --port 8772 --model-url http://127.0.0.1:8780
```

The GPU adapter is a **serial Transformers diagnostic loop**, not production SGLang/vLLM integration. Extra-object/unrestricted-value syntax currently uses XGrammar as a temporary syntax helper; native runtime acceptance still checks collisions, duplicate keys, and budgets. Shared native lexical tables are now prepared before requests and their AOT time is reported separately. Late-bound local profiles and IPC still have costs.

Local token masks reserve completion/EOS for their hole. This is **not yet a proof that all remaining model calls fit the document-wide token budget**. The supported contract currently permits an explicit terminal failure. No formal verification or serving-throughput improvement is claimed.

## Next implementation gates

1. Implement exact numeric assertions and the regular-language constructor; these are the first blockers in most remaining original tasks. Do not promote them through post-validation alone.
2. Complete disjoint key construction, reference/dialect adapters, collection capacities/matching constraints and remaining isolated structural rules; rerun all legal/illegal probes without weakening the schemas.
3. Resolve semantic hole granularity and presence decisions using the retained development traces. Keep failed pilots and compare prompt/model/protocol variants separately.
4. Move to the real serving integration and optimize only validated components. Report AOT preparation, request latency, model tokens, semantic success, and throughput separately, then run held-out benchmark sweeps.


## Follow-up diagnostics

After correcting the reasoning/answer separator, the **8B reasoning-on** pilot
passes T03's complete extraction check and T07's missing-evidence check at the
correct path, `/spore_count_estimate`. This is a separate 8,192-token-budget
ablation, not a replacement for the reasoning-off table above. The earlier
reasoning run had a framing bug: a transport newline could select a failure-only
language. Its raw data is retained and is not counted as successful abstention.

The **XGrammar arbitrary-key-order** pilot passes schema validation on all five
implemented generation targets and passes the T01/T03/T06 semantic checks without
reasoning. T07 still invents a count. Therefore the fixed-order baseline's T03
failure is not evidence of an unavoidable semantic limitation of XGrammar.

[Corrected reasoning pilot](../experiments/results/pilot_20261125_implementation/reasoning-8b-v3.json)
· [Arbitrary-order baseline](../experiments/results/pilot_20261125_implementation/xgrammar-any-order-8b.json).

Finite unique arrays now also support one finite-domain `contains` predicate and
its min/max matching counts. Exhaustive small-language tests cover all feasible
counts, matching counts, orders, and byte limits. No general matching-predicate
solver runs during generation; nonfinite and nonunique matching constructors are
still pending.


## Live workbench verification

All **106 local unit/integration tests pass**. The HTTP pilot uses the same compile
and model handoffs as the workbench buttons, retaining full decision/prompt/answer
traces. Its first reasoning-on run passes all four custom semantic checks: T01,
T03, T06, and the missing-measurement abstention in T07. T02 falsely abstains on a
witness-only request. The supplemental finite unique/matching array remains
schema-valid but chooses the wrong semantic matching count. It is explicitly an
authored example, not a new benchmark task.

The v2 HTTP file records backend-unavailable failures during a server restart;
it is an infrastructure diagnostic, not a model-quality result. A fresh v3 run
uses clearer generic witness instructions and a dedicated matching-count stem.
Earlier failed runs remain unchanged. The browser also exposed a configuration
race that left model buttons disabled after a successful health response; this
has been fixed and the actual Ask model button successfully filled a calendar
field. Health requests now run independently of the serialized GPU generation.

[First HTTP pilot](../experiments/results/pilot_20261125_implementation/workbench-http-8b.json).

The completed v3 HTTP diagnostic fixes the authored matching example: the model
chooses one matching item and emits `["green", "blue"]`, with no retries. T02 no
longer falsely abstains at its first numeric field, but later reaches the local
model-token limit on the additional-fields hole. It remains an unsuccessful
original benchmark generation, not a pass. The prompt change is therefore a
partial improvement, not a solution to all semantic/completion issues.

[Revised HTTP pilot](../experiments/results/pilot_20261125_implementation/workbench-http-8b-v3.json).


## Session closure

The browser's Run remaining holes action completed T01 with the correct event
facts. The GPU workspace was synced locally with **zero post-sync differences**
and pod `v581v2f0hy6bt5` was stopped at 01:32 UTC on November 26, before the
approved 01:37:47 UTC deadline. The local workbench remains available for manual
execution; learned hole filling requires a newly authorized GPU session. The
lifecycle guard remains enabled. The two previously stopped pods
`9duw9vck9hpe4i` and `miwhymlu2kqrrq` were permanently deleted with explicit user
authorization. No repository push is claimed by this checkpoint.

### Typed OCaml pipeline and next GPU smoke (November 25, evening)

Commits `e639c846` and `b8feada3` introduce the typed plan IR, decoded schema AST, explicit normalization, typed diagnostics, and module interfaces. Lowering consumes `Schema.t` directly. All 122 compiler/runtime tests pass; all 38 development schemas at three byte budgets produce the same parsed artifacts/errors as pre-refactor v13 (114 comparisons). Current original-suite readiness remains five generation schemas compiled, fourteen pending, and five expected errors handled correctly. This refactor adds no coverage claim.

The replacement RTX 4090 pod `hkxyslvwqschyg` is in the user-authorized session ($0.89/hour plus storage), with the lifecycle guard enabled and an initial two-hour safety deadline from 02:03:16 UTC November 26 (8:03:16pm Central November 25). Toolchain setup is still running. A detached `live_targeted_smoke.sh` waits for setup's `READY`, then runs S06 and S11 across all five comparison modes at 128 total generated tokens. It stops after the smoke; no automatic larger sweep. Remote root: `/root/kv_cache_research/frozen-gpu-snapshot`; log `live_targeted_smoke.log`; planned raw result `experiments/results/pilot_20261125_targeted/smoke-8b-128.json`. The compiler snapshot is pre-refactor commit `a2f1cdbb`; source and executable hashes are recorded by the comparison driver. No new model results are claimed yet. Sync raw artifacts before analysis. Updated local task rubrics can be applied to a separate derived report after sync without changing the raw report.

### Native masks for bounded Unicode strings

The native mask server and standalone mask CLI now support `minLength`/`maxLength` through a product of the canonical UTF-8 JSON string automaton and a code-point counter. Upper-unbounded counts saturate at the minimum; finite upper bounds are intersected with the byte limit. Compilation prepares token edges and token/byte completion distances; token generation performs table lookup. The byte-table loader now accepts 256-byte alphabets while preserving existing 128-byte regex artifacts. The live model adapter routes bounded strings to these native masks rather than reporting `UNIMPLEMENTED_NATIVE_HOLE_MASK`.

Validation: 126 regression tests passed, plus the newly added focused live-adapter test. The new independent oracle enumerates token continuations and checks Unicode/escaped-character lengths and completion within both limits. This closes a mask/runtime gap for an already accepted schema feature; it does not change the original suite's compiler-coverage count. Per-domain table preparation is still lazy in the diagnostic adapter and must be measured separately from token-loop work; moving all domain preparation before request execution remains pending.

### GPU smoke completed; selected full comparison running

The initial GPU setup finished and all 117 snapshot regression tests passed on Linux. The two-task Qwen3-8B smoke is now synced, independently revalidated, and committed (`ff237e46`). S06 completed correctly in ours/plain/both XGrammar modes; strict llguidance rejected `uniqueItems`. S11 completed correctly in ours with two model-generated tokens and 1,125 output bytes; all four baseline modes exhausted 128 tokens with unparseable partial JSON. See the [targeted results](targeted_contract_stress/README.md) for limits on interpreting this result, especially absent forced-token fast-forwarding and cold baseline setup costs.

After inspecting the smoke, the unchanged 14-task selected suite was launched at a 2,048-token cap across all five systems on the same authorized pod. Remote PID at launch: 28876; log `frozen-gpu-snapshot/live_targeted_full.log`; raw report `frozen-gpu-snapshot/experiments/results/pilot_20261125_targeted/full-8b-2048.json`. The last observation confirmed the process live after model loading. Keep the lifecycle guard enabled; sync raw results before analysis. The initial safety deadline is unchanged.

Exact decimal groundwork (`fbf045e8`) adds a Zarith-backed OCaml module and 14,140 rational-oracle unit cases. It is deliberately not advertised as numeric-schema generation support: assertion lexeme decoding, numeric constructors, and corresponding constrained value masks remain required. The original 24-task coverage gap therefore remains visible.

### Exact schema decoding and partial selected-suite evidence

`3e2b0fd3` replaces float-based schema input with an exact numeric-lexeme JSON boundary, adds normalized numeric assertions to the typed AST, and rejects exact empty numeric intervals. Source-schema metadata is syntax-validated and omitted before the C++ executable-plan parser, avoiding irrelevant metadata overflow. All 131 Python regressions and OCaml arithmetic tests passed; 114 existing artifact/error comparisons remained identical. Nonempty numeric assertion schemas still explicitly await constructive plans and masks. `c0e8c515` additionally allows definition/resource metadata beside static `$ref`, with actual assertion siblings and unsupported dialects still rejected; four focused reference tests passed.

A synced **partial** 2,048-token report (not the final scorecard) shows S02: ours returned a valid witness in 16 model tokens; plain and any-order XGrammar returned valid witnesses in 33 tokens; fixed-order XGrammar exhausted 2,048 tokens with an unparseable prefix followed by repeated whitespace; strict llguidance rejected `if`/`then`/`else`. The any-order success must remain visible: this is a fixed-order configuration failure, not a general XGrammar generation failure. S02 has no factual source target and is scored only for conformance. Full-run PID 28876 remains the job to monitor; source and settings have not been modified during the run.

### Selected GPU comparison completed

The frozen v13 run completed all 70 task/system pairs. Raw results and the full log were synced before independent revalidation. Ours/plain/XGrammar-fixed/XGrammar-any-order/llguidance produced 14/13/13/14/4 valid documents, respectively. Semantic rubrics passed 11/11/12/12/4 of 13 scored tasks. Our S05 fabricated an unsupported count, and S10 incorrectly omitted requested optional fields. Keep these failures visible; the selected suite does not establish overall superiority. See the targeted-suite README for task-level interpretation and baseline limitations.

### v14 numeric constructor and follow-up pilot

`66f440e0` adds exact bounded/one-sided integer DFAs and zero-sided real domains. All 141 local Python regressions and OCaml arithmetic tests passed. Original-suite readiness is now six of nineteen generation schemas, twelve pending constructors, one unsupported legacy dialect, and five expected errors. Scripted T12 reachability accepts the upstream reference and rejects all three invalid probes; this is not a learned-model result. Its frequency automaton has 69 states; its nonnegative frame-number automaton has 13.

The immutable follow-up snapshot is `/root/kv_cache_research/numeric-v14-snapshot`, source through `3c828c07`. `run.sh` first installs Zarith, builds OCaml/C++, and runs the full Linux regression gate. Only on success does it run T12 across all five systems, then S05/S10 with the generic presence-prompt correction, then the separate evidence-gate ablation. All use the same pinned Qwen3-8B, reasoning off, no retries and 2,048 generated tokens. Raw planned outputs are under `experiments/results/pilot_20261125_numeric`; log `run.log`; shell PID 29666 at launch. No follow-up GPU success is claimed yet. The original v13 comparison is preserved. Guard and initial deadline remain enabled.

### Exact workbench input and direct numeric AST lowering

`0b8b61e8` replaces generated-regex-text reparsing with direct `Regular_language.expr` construction. Local regression checks pass. The workbench now sends schema text intact and uses exact decimal parsing at its HTTP boundary; browser `JSON.parse` no longer rounds schema bounds before compilation. Manual browser checks rejected `minimum: 1.00000000000000000001, maximum: 1` as unsatisfiable and completed `1000` from the three-byte answer `1e3`. All 145 local tests passed, including HTTP transport checks. The workbench is running in manual mode at http://127.0.0.1:8772; the GPU is occupied by comparison runs.

### Live workbench verified with T12

All three v14 GPU comparisons completed and were synced. T12 passed schema and semantic checks in ours/plain/both XGrammar modes (93 versus 173 model tokens); llguidance rejected its conditional. The generic presence prompt fixed S10, while the separate evidence gate failed to fix S05 and remains off by default. Raw and derived results are linked from the suite READMEs.

The local workbench at http://127.0.0.1:8772 is now connected through an SSH tunnel at local 8780 to the same RTX 4090 session. Backend PID 36686 runs the frozen v14 snapshot in `/root/kv_cache_research/numeric-v14-snapshot`; log `hole-server.log`. The backend uses `TVM_FFI_DISABLE_TORCH_C_DLPACK=1` to skip the optional extension that repeatedly failed JIT compilation in comparison runs; this is a functional UI configuration, not a comparable latency measurement. The newer local compiler uses the direct numeric AST pass and produces the same v14 wire contract.

Browser Run remaining holes completed the original T12 task with reasoning off, native masks on, and 93 of 2,048 model tokens. Its displayed output independently passed both schema validation and the source-fact rubric. Browser checks also confirmed exact large-integer display (`9007199254740993`). See `experiments/results/pilot_20261125_numeric/workbench-t12.json`. No factual correctness guarantee is claimed: S05 remains a known learned-model grounding failure. The GPU lifecycle guard remains enabled; the original safety deadline is still 04:03:16 UTC unless extended through maintained tooling in a later checkpoint.

The same authorized RunPod session's safety deadline was extended with the maintained interactive guard tool to **04:53:08 UTC November 26 (10:53:08pm Central November 25)** for ongoing implementation and live UI testing. Pod `hkxyslvwqschyg` remains $0.89/hour plus storage. Inactivity protection was not disabled; the final dry-run confirmed active processes.

### v15 explicit numeric-profile compilation

Committed compiler `4f1399c6` constructs exact decimal intervals and multiples
within explicit numeric representation limits; it emits minimized finite DFAs.
All 155 regression tests passed locally, followed by two additional native-mask
and exact-metadata handoff tests. With 16 significant digits and orders −12…12,
the frozen original 24-task compilation sweep accepts 14/19 generation schemas
and produces all 5 expected rejection codes. See
[numeric profile semantics and raw evidence](numeric_constructor_profile.md).
This supersedes the earlier compilation-readiness count only under those stated
limits; it is not a revised GPU success count.

The v15 GPU pilot uses a separate frozen snapshot at
`/root/kv_cache_research/numeric-v15-snapshot`, source `4f1399c6`.
Its initial tasks are T14 (water measurements with small positive lower bounds)
and T19 (seed accessions, bounded numeric measurements, nested batches).
All five comparison systems use the unchanged original schemas. Our constructor
profile is explicit in the report; baselines retain their native numeric domains.
The v14 UI backend pauses during GPU comparisons. The same authorized RTX 4090
session remains guarded at $0.89/hour; the current deadline is 04:53:08 UTC.

The same-session guarded deadline was extended through maintained tooling to
05:53:08 UTC (23:53:08 Central), epoch `1795672388`, to investigate the T19
handoff failure. The guard remains enabled; this is not a new billed session.
The v15 snapshot passed all 155 Linux regression tests. Local follow-up tests
now total 160 and pass, including replay of all 14 compiled reference documents
through the runtime. Reference replay is explicitly scripted, not semantic
model evidence. It found and fixed decimal serialization in the legacy/compact
prompt interfaces; numeric fixture answers use the documented canonical wire
spellings. These later fixes are not retroactively applied to the GPU pilot.

### v21 disjoint pattern dictionaries (2026-11-26)

The typed OCaml AST now represents `patternProperties`, normalization traverses
its children, and lowering emits a `Dictionary` plan for closed objects with
disjoint regular key languages and no named or required fields. Exact DFA
intersection rejects overlapping key languages before impossible value branches
are removed. The runtime offers finish/add, a feasible key domain, a fresh key,
and that domain's typed value plan. It reserves the value's minimum byte cost
before requesting the key. Dynamic value descriptions reach the model prompt.

Mixed named/pattern properties, open pattern dictionaries and property-count
assertions remain explicitly unsupported by this constructor. Original T04
still requires a verified Draft-07 compatibility adapter; this checkpoint does
not claim an additional original-suite acceptance.

Validation: OCaml build/tests and C++ build passed; all **204 Python regression
tests passed** (155.080 seconds). New cases cover cyclic key languages, overlap
rejection, finite key-domain exhaustion, duplicate keys, exact byte limits,
exhaustive small Boolean dictionaries, and nested prompt metadata. This is CPU
constructor evidence, not a new GPU success count.

### Compact bounded-string masks

For strings with `minLength` zero and finite `maxLength`, mask preparation now
keeps the canonical JSON codec's 16 lexical states and stores decoded character
counts in session state. Per-state Pareto frontiers represent completion costs
in bytes, characters and tokens (including EOS). Every transition remains
available precisely when a completion fits all three remaining budgets.

Why this is exact: with no positive minimum character count, removing a cycle
from a lexical-state completion cannot increase any of its nonnegative costs.
Every nondominated completion therefore has a simple lexical-state path, which
is covered by at most 15 edge-relaxation rounds. This argument does **not** apply
to positive minimum lengths; those retain the existing exact counter-product
implementation. Token vocabularies need not provide single-character tokens.

The compact representation avoids duplicating vocabulary transitions for every
possible character count and avoids a state-by-byte-budget matrix. Preparation
still depends on vocabulary size and completion-frontier size; this is not a
claim that all regex or length-bound combinations have cheap compilation.
206 Python regressions and eight focused Linux tests pass. See the
[controlled real-vocabulary and GPU pilot](../experiments/results/pilot_20261126_compact_strings/README.md).

The controlled T08 GPU rerun now produces a schema-valid completed document in
124 model tokens, without retries. All answers preceding `/field_notes` match
the failed run. Independent validation followed raw-data sync; this is a
conformance-only result, not a semantic-accuracy claim. The workbench exposes
that completion policy explicitly, with source-grounded modes retained.

### v22 typed additional properties

`Plan.object_plan` now carries `Closed | Open of plan`, replacing the Boolean
open-object flag. Extra values execute their typed plan, and the key hole reserves
that plan's minimum output cost. Required names absent from `properties` use the
`additionalProperties` schema. Declared names remain excluded from dynamic keys,
including names whose impossible optional value plans were removed.

Forty-one focused tests pass, including exhaustive small Boolean dictionaries
across byte budgets, required undeclared string keys, nested array values,
impossible extra domains, and declared-key exclusion. Full regressions are in
progress. This is a later local constructor change; the running original-suite
GPU experiment remains frozen at v21.

The typed-extra-value checkpoint passed all **217 regressions**. A subsequent
extension handles `dependentRequired` on open objects by promoting every named
trigger/consequent into a structural slot with its original additional-value
schema. Dynamic key generation excludes those names, so dependencies cannot be
bypassed. Existing closed-object closure and byte-budget rules are reused.
Six dependency tests pass, including the unchanged supplemental D08 schema's
valid nested page configuration and invalid missing-`sequence` fixture. The
extended full regression run is pending; no D08 live-model claim is made.

The open-object dependency extension passed all **220 regressions** in 163.188
seconds. A workbench HTTP smoke generated `{"id":"three"}` for a required
undeclared key constrained by `additionalProperties: {"type":"string"}` at the
exact 14-byte output boundary. The frozen GPU comparison still uses v21, so
these later local features are not retroactively credited to that run.

### Standard annotation semantics

Unknown keyword names are now preserved in `source_schema` and model-facing
metadata but omitted from assertion lowering, as recommended by JSON Schema
Draft 2020-12 core §4.3.1. The complete standard keyword-name set, plus legacy
keywords, remains visible: an unsupported standard assertion is still rejected,
not silently treated as an annotation. Explicit vocabulary declarations remain
unsupported. Unknown payloads are opaque, including nested keyword-looking text.
For example, `nullable: true` does not make a `type: string` field accept null.
Unknown siblings of a static reference likewise do not create intersections.

Thirteen focused tests pass. Original supplemental D16 and D18 schemas now
compile and their valid/invalid fixtures replay correctly, using each fixture's
schema pointer (D18 includes examples of a nested range-array schema). This is
CPU constructor evidence; no live-model result is claimed for these cases.
See [the standard's unknown-keyword rule](https://json-schema.org/draft/2020-12/json-schema-core#section-4.3.1).

The annotation-semantics checkpoint passes all **224 Python regressions**
(161.715 seconds), plus the OCaml tests. The frozen v21 GPU run remains separate
and has independently validated its first 16 synced completions; final totals
and the same-policy baseline comparison are still pending.

### Completed frozen original-suite GPU checkpoint

The frozen v21 compiler/client, Qwen3-8B and compact string-mask backend completed
all **19/19 original generation tasks** with independently validated documents,
plus **5/5 expected compiler errors**, without retries. Raw artifacts were synced
before validation. This uses conformance-only completion, 2,048 total model
output tokens per task, 8,192 output bytes and the documented decimal profile.
It does not establish semantic accuracy or complete support for the broader
selected subset. The matching-policy baseline run is active; no new comparative
advantage is claimed until those rows are independently validated.

Content vocabulary keywords (`contentEncoding`, `contentMediaType`,
`contentSchema`) are preserved as annotations, as selected in the support policy.
They do not trigger decoding or validation of a string's embedded document.
Five annotation tests pass, including independently checked strings whose
embedded content is deliberately malformed. See
[Draft 2020-12 validation §8](https://json-schema.org/draft/2020-12/json-schema-validation#section-8).

### Local field-presence alternatives

An object with `anyOf` or `oneOf` branches of the form
`{"required":["field"]}` now lowers to exact local presence alternatives.
The ordinary parent assertions remain in every residual object plan. `anyOf`
requires the selected field but permits other alternatives' fields; `oneOf`
also forbids their presence. Duplicate branches count separately for `oneOf`,
as required by exactly-one semantics. Required undeclared fields still obey
the parent's additional-property rule. Dependencies, conditionals and explicit
negation combined with this subsystem remain outside the selected initial policy.

Compilation builds at most one residual object plan per distinct named trigger;
it does not enumerate all optional-field subsets. The existing budget-aware
object executor retains unrelated optional fields and reserves completion costs.
Runtime selects a feasible branch and executes it without SAT, retries or repair.
This constructor requires an explicit object type; it does not silently exclude
non-object values from an untyped schema.

The unchanged JSONSchemaBench Codeship schema (supplemental D24) now compiles.
Six authored instance probes against that original schema agree with its
independent validator: the empty root and `image`-only/`build`-only services are
reachable; services with neither field, both fields, or an unknown field are
blocked. These are CPU constructor probes, not learned-model results or original
benchmark tasks. Five focused tests also check all small field subsets, byte
boundaries, duplicate branches, and additional-property scope.

All **240 Python regressions** pass (170.462 seconds), plus OCaml unit tests.
The [supplemental compile-only audit](../experiments/results/pilot_20261126_draft7/supplemental-presence-summary.json)
now records 14 compiled schemas, four pending constructors, two unresolved
expected-success rejections, and five matching expected rejections. The raw
compiler output is preserved alongside the summary; these counts are not GPU
completion counts.

### Exact numeric conditional controllers (artifact v24)

Isolated conditional dispatch now accepts finite numeric controllers as well as
string, Boolean and null controllers. Guard membership uses exact JSON equality:
`1` and `1.0` match, while `true` and `1` do not. Structured controllers and
cross-controller chains remain outside this constructor. Consequences retain
the existing required-field-only boundary.

The typed dispatch branch stores a `Literal_value.t`; the compiler emits exact
JSON wire text for the committed controller. Numeric choice metadata is also
transported as text, decoded exactly by the prompt adapter. Later prompts and
the final document therefore retain values above binary floating-point precision.
An HTTP workbench check selected `9007199254740993`, observed that exact value in
the next hole's committed context, and emitted the same final integer.

An optional controller whose domain is empty under the numeric profile still
retains its absent alternative. If no branch then fits, the diagnostic remains
`NO_INSTANCE_WITHIN_LIMITS`, rather than claiming original-schema unsatisfiability.
Four focused tests include 64 independent oracle comparisons for required and
optional controllers, guard-required presence, and conditional consequences.

The full v24 regression run passed 244 tests (176.534 seconds). A subsequent
diagnostic refinement records partially pruned controller domains as well as
fully pruned ones; all 25 conditional/finite-pipeline tests pass after that
refinement (10.772 seconds). The GPU run remains frozen on v21 and is not evidence
for this new constructor.

### Document-local named anchors

The static resolver now indexes `$anchor` declarations in recognized schema
locations within the root resource and resolves `#name` references AOT. Aliases
and repeated independent uses retain their original value alternatives. The plan
contains no reference operation, and the original source schema remains intact.
Anchor spelling and duplicate detection follow the
[Draft 2020-12 Core anchor rules](https://json-schema.org/draft/2020-12/json-schema-core#section-8.2.2).

Instance values, unknown annotation payloads, and nested `$id` resource trees do
not populate the root resource's anchor namespace. Draft-07 `$anchor` is not
reinterpreted as a 2020-12 declaration. Missing root anchors report
`MISSING_DEPENDENCY`; recursive productivity, nested resource resolution,
percent-encoded fragments, and reference assertion siblings remain separate
constructor gaps.

Twelve reference/dialect tests and ten schema-AST/annotation tests pass, plus
OCaml unit tests. The anchor tests include independent validator comparisons,
alias chains, missing targets, invalid names, duplicate declarations, opaque
payloads and resource boundaries. No broader whole-schema coverage increase is
claimed from this resolver increment.

URI-encoded document-local fragments are now decoded once, with UTF-8 and
percent-escape validation, before pointer-token escaping is interpreted.
Spaces, Unicode, literal percent signs, plus signs and escaped slashes retain
their distinct meanings. Encoded aliases also participate in cycle detection.
This implements the URI-fragment representation described by
[RFC 6901 §6](https://www.rfc-editor.org/rfc/rfc6901#section-6); nested resources
and reference assertion siblings remain unfinished.

Fourteen reference/dialect tests pass, plus OCaml tests. Twenty-seven instance
comparisons use the independent validator. An additional 27 direct runtime
checks cover pointers whose leading slash is itself encoded: the installed
`referencing` oracle classifies these as anchor lookups and raises, so those
checks are explicitly **not** counted as independent-oracle evidence. Their
expected outputs come from the known referenced enum. No corpus inputs or
validator outcomes were rewritten to conceal this limitation.

### Reference-scope conformance defect and regression

A directed review found a real invalid-success defect in `d2f19eb0`: a root
pointer could jump directly below a nested `$id` and bypass the existing
unsupported-resource check. A relative reference at that location was then
resolved against the root. In the reproducer, the compiler emitted `"root"`,
while the independent validator required `"child"`.

The resolver now records nested resource boundaries at recognized schema
locations and rejects pointers crossing them until scoped resolution is
implemented. It does not confuse a definition named `$id` with a declaration.
Both Draft 2020-12 and the Draft-07 adapter have regression tests demonstrating
the differing valid instance and the explicit `CONSTRUCTION_UNAVAILABLE`
result. This closes an invalid-success path; it does not claim nested-resource
support. Fifteen focused reference/dialect tests pass.

After this fix, all **250 Python regressions** pass (175.207 seconds), plus
OCaml unit tests. This includes the original-suite fixture reachability checks;
it is not a new GPU completion run.
