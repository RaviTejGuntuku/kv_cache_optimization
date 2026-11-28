# JSON generation design: scope and composition

Status: baseline scope accepted; architecture specified, not yet implemented or formally verified.

**Implementation roadmap:** [Phases, testing gates and the 25-schema development suite](implementation_roadmap.md).

**Paper draft:** [Revised abstract and candidate system names](paper_abstract_and_names.md).

**Architecture overview and implementation roadmap:** [system_architecture.md](system_architecture.md). Serving recommendations and future proof boundaries live in [serving_and_verification.md](serving_and_verification.md). Focused prompt specifications live in [hole_prompt_templates.md](hole_prompt_templates.md); this document retains the detailed invariants and design history.
Updated: 2026-11-24. **Start with §20 for the authoritative implementation baseline and §§22–23 and §25 for the current serial model–generator contract and reusable prompts. Parallelism and an alternative learned filler are deferred in §24.** Earlier sections preserve the design history.

**Latest execution decision (2026-11-24):** resolve feasibility ahead of time;
materialize detailed execution plans layer by layer only when reached. See §13.
This supersedes the requirement to eagerly construct every detailed continuation
in §10; it does not defer feasibility solving to requests.

2026-11-24 follow-up: §§9–12 compare conservative conditionals with unrestricted
conditional composition compiled ahead of time (AOT), specify the model/runtime
handoff, and review witness-generation work. AOT is the preferred execution
direction if we pursue unrestricted conditionals. Subsequent 2026-11-24 decision:
choose the conservative alternative for now; retain unrestricted AOT as a future
alternative. See the [conditional coverage screen](conservative_conditionals_coverage.md).
The subsequent [AOT scale audit](conditional_aot_scale.md) finds that 161/176
conditional-bearing cached schemas contain at most six explicit conditions, and
some large outliers are single-tag dispatches. This supports evaluating broader
AOT support; it does not silently change the selected scope or measure compiler time.

2026-11-23 follow-up: [benchmark composition screening](composition_patterns.md)
measures nesting and reference-mediated combinations across the target pools.
The [AllSAT follow-up](allsat_design_tradeoffs.md) distinguishes full enumeration,
joint model selection, pilot cutoffs, and measured structural screening policies.
The [choice-interaction audit](choice_interaction_coverage.md) applies a conservative
field-overlap screen to the selected rule, with per-suite counts and actual corpus
examples; these are provisional screening results, not final compiler coverage.

## 1. Target benchmarks

| Benchmark | Our evaluation target | Task selection |
|---|---|---|
| [Benchson](https://github.com/BenchsonTheJsonBenchmark/benchson) | Semantic quality + schema conformance | Create-by-description; preserve the supplied context |
| [mdonigian compliance benchmark](https://huggingface.co/datasets/mdonigian/json-schema-compliance-benchmark) | Semantic quality + schema conformance | Supplied prompts and reference outputs |
| [ExtractBench](https://github.com/ContextualAI/extract-bench) | Semantic quality + schema conformance | Contextual AI's document extraction benchmark |
| [JSONSchemaBench](https://github.com/epfl-dlab/jsonschemabench) | Schema conformance | Schema-only generation |
| [SchemaBench](https://github.com/thunlp/SchemaReinforcementLearning) | Schema conformance | Schema-only generation splits |

These are targets, not completed experiments. Score compilation acceptance,
valid completed output, and semantic quality separately. Report excluded cases
and reasons against the original benchmark denominator.

The [cumulative scope screen](cumulative_scope_coverage.md) combines the recorded
restrictions, including general object uniqueness, without
double-counting exclusions. It supersedes using any single-feature screen as an
overall support estimate. Candidate/review/excluded are static screening statuses,
not measured compiler acceptance or successful generation.

The implementation targets **JSON Schema Draft 2020-12**. Benchmark schemas may
use older drafts: retain the original dialect when evaluating originals; label
any migration or equivalent rewrite separately. Never silently reinterpret them.

## 2. Selected feature-scope decisions

**Confirmed 2026-11-23:**

1. **Reject interacting composition of `allOf`, `anyOf`, and `oneOf`.**
   Reject combinations that jointly constrain the same choice. Allow applicators
   governing separate choices, including when they are nested in the schema.
2. **Reject dynamic references (`$dynamicRef`).** Do not implement dynamic-scope
   reference resolution or silently treat `$dynamicRef` as an ordinary `$ref`.
   Ordinary static `$ref` remains in scope; bounded static-reference recursion is
   selected in §15 (2026-11-24).
3. **Conservative conditionals, selected 2026-11-24.** Start with the finite,
   single-controller, isolated-consequence fragment in §9. Reject conditional
   chains and unhandled interactions explicitly. The unrestricted AOT alternative
   remains documented, but is not the initial support policy.

**Reaffirmed 2026-11-26 (T23 review):** keep the composition boundary even
when a particular rejected composition is easy. Do not add singleton-wrapper
normalization exceptions to admit Avro through this boundary. References must
not hide same-instance composition. This preserves the distinction above between
interacting composition and independent choices at child instance locations.
No compiler-policy relaxation was made during the rejection review.

These are explicit unsupported-feature decisions, not permission to ignore or
weaken the corresponding constraints. The compiler must report unsupported use.
The benchmark evidence for decision 1 is recorded in the
[choice-interaction audit](choice_interaction_coverage.md); its pass/reject/review
counts are provisional screening results, not final compiler support rates.

This is a restriction on interacting constraints, not a keyword ban or a lexical
nesting-depth limit. Sibling placement on the same object alone does not establish
that the choices interact. Likewise, placing alternatives under different property
paths does not prove independence if other rules connect them.

The selected design does **not** use a compile-time timeout, a 64-alternative cap,
or partial AllSAT enumeration to define support. Accepted schemas must compile
completely under the supported rules, without silently dropping valid alternatives.
Unsupported composition is rejected explicitly. Earlier bounded SAT/AllSAT proposals
are superseded; their analysis is retained as background.

Static nonrecursive references must be resolved for this analysis so references
cannot hide composition. Dynamic references are omitted; recursive static references
use the graph-based, bounded generation policy in §15.
The exact compiler-checkable definition of separate versus interacting choices
remains an implementation/proof obligation, not a settled complexity theorem.

Regular expressions are restricted to regular languages with DFA-based handling.
Numeric assertions are in target scope (clarified 2026-11-24); see §17.
Restricting regexes does not by itself make arbitrary composition easy.

The standard defines composition semantics in
[Core §10.2](https://json-schema.org/draft/2020-12/json-schema-core#section-10.2).
Arbitrary `allOf` of `anyOf` clauses over Boolean-valued fields can encode 3-SAT.
This gives an NP-hardness lower bound for witness existence even without `not`,
recursion, or numerical assertions. It does not imply ordinary schemas are slow.

## 3. What a blanket ban would reject

Fresh source inspection: Benchson create/test (150 rows), mdonigian (500 rows),
and all five ExtractBench schema files. Counts below are syntactic keyword
presence, including definitions—not measured difficulty or activated coverage.

| Corpus | Contains `allOf` | Contains `anyOf` | Contains either |
|---|---:|---:|---:|
| Benchson create/test | 9/150 | 17/150 | 24/150 |
| mdonigian | 13/500 | 13/500 | 25/500 |
| ExtractBench | 0/5 schemas | 5/5 schemas | 5/5 schemas |

A policy rejecting either keyword anywhere would reject those original schemas.
Equivalent rewrites can recover some. These counts are not projected rejection
rates for the proposed restricted compiler. JSONSchemaBench and SchemaBench have
not received a full corpus audit for this decision; no loss percentage is claimed.

## 4. Concrete sacrifices and what to retain

Examples below are source fragments or explicitly abbreviated patterns. Small
instances illustrate the fragment, not necessarily the entire benchmark schema.

| Source | Actual purpose / schema pattern | Illustrative instance | Recommendation |
|---|---|---|---|
| ExtractBench research, `properties.venue` | `anyOf: [{type: string}, {type: null}]`: missing publication venue | `null` or `"NeurIPS"` | Keep nullable alternatives |
| ExtractBench finance 10kq, `$defs.value` | `anyOf` number/string/null: measurements, textual ranges, missing values | `42`, `"33–37"`, or `null` | Keep alternatives distinguished by JSON type |
| ExtractBench résumé, `properties.skills` | `anyOf` array of strings / object mapping categories to arrays | `["Python"]` or `{"Languages":["Python"]}` | Keep both shapes; semantic context selects one |
| Benchson `babelrc`, root `allOf` | Reusable Babel options plus environment-specific options | `{"comments":false,"env":{"production":{"compact":true}}}` | Keep compatible object composition |
| mdonigian `eval-309`, root `anyOf` | Require `photographic_record` OR `collection_label`; both allowed | `{"collection_label":"PNW-07"}` | Keep small presence alternatives; no tag required |
| mdonigian `eval-276`, root `allOf` | If `pasteurization_status` is `raw`, require `batch_trace_code` | `{"pasteurization_status":"raw","batch_trace_code":"B17"}` | Keep local conditional requirements |
| Benchson `grunt-watch-task`, `definitions.optionsWithEvents` | `oneOf` object branches: `events` is an array or a string | `{"events":"changed"}` or `{"events":["changed","added"]}` | Allow provably exclusive field-type branches, not only explicit tags |

**A tag-only restriction loses useful schemas too.** The two presence alternatives
in `eval-309` overlap when both fields exist. This is valid `anyOf` behavior; do
not turn it into exclusive choice. Keeping only one branch may remain schema-valid
but lose the ability to express the answer warranted by the source document.

The Grunt case has a subtlety: `{}` satisfies both branches and therefore fails
`oneOf`. A compiler must derive that `events` is necessary when generating this
options object. It cannot simply pick a branch and assume exclusivity.

Retaining a pattern does not promise support for its entire containing schema.
For example, mdonigian's full examples can contain other conditional or collection
interactions needing review. Babel and Grunt are older-draft schemas.

## 5. Selected composition policy: examples

These are illustrations of the scope decision, not a complete acceptance algorithm.

| Pattern | Decision under the composition rule |
|---|---|
| `anyOf` string/null for one field, and a separate `anyOf` number/null for another field, with no connecting constraints | Allow: separate choices |
| Outer alternative chooses an object shape; a descendant field has its own independent type alternative | Allow: nesting alone is not composition |
| `allOf` intersects two `anyOf` alternatives that constrain the same field/value | Reject: the applicators combine to constrain the same choice |
| Multiple clauses across fields jointly constrain their alternative assignments | Reject: coupled choices, even if there is no visible operator nesting |
| Sibling applicators concerning separate choices | Do not reject solely because they are siblings; establish that their constraints are separate |

`if`/`then` is not banned by this decision. Its interactions with alternatives,
negation, dependencies, and other keywords need explicit treatment in the supported
fragment. The decision does not establish that all remaining JSON Schema features
are tractable. A lone `oneOf` still requires exact exclusivity; a lone `anyOf` must
retain its inclusive semantics.

The corpus recommendations in §4 describe useful patterns, not unconditional
acceptance of their complete source schemas. Earlier counts based on keyword
nesting or sibling placement do not measure coverage under this selected rule.

## 6. Compiler and model responsibilities

| Phase | Selected responsibility |
|---|---|
| Compile | Resolve supported static references, identify unsupported composition, and completely compile supported constraints |
| Plan construction | Preserve valid alternatives and enforceable value holes; establish feasibility AOT, but defer detailed layer materialization as specified in §13 |
| Generation | Materialize reached layers using precomputed feasibility; let the model choose semantic alternatives and values; execute and enforce the plan |

Do not deterministically select one convenient witness in place of preserving
semantic alternatives. Do not enumerate a prefix of the solution space and treat
it as complete. General SAT/AllSAT solving is not the selected fallback for rejected
composition, either during compilation or during generation.

This decision does not settle the model's joint versus sequential choice interface
or claim that schema independence implies semantic/probabilistic independence.
The AOT conditional alternative in §9 is a new proposal, not a reversal of the
selected source-schema composition restriction or a runtime SAT fallback.

## 7. Next validation step

Specify an exact, conservative recognition rule for separate versus interacting
choices, including references and sibling constraints. Test it against the concrete
benchmark schemas and report acceptance/rejection reasons. Measure compile-time,
plan size, schema conformance, completion, and semantic quality without using the
superseded 64-option or compile-time cutoffs as support criteria.

## 8. Evidence and reproducibility

Inspected 2026-11-22:

- [Benchson create/test snapshot](https://huggingface.co/datasets/aviv1ron1/Benchson/blob/7962b0947f7d96eb3a0e6b9b928d939c7f3061a6/create/test.jsonl).
- [mdonigian snapshot](https://huggingface.co/datasets/mdonigian/json-schema-compliance-benchmark/blob/0435570007cd6f06b2775021d23d8547e2eb6e3a/json_schema_compliance.jsonl).
- ExtractBench files under `dataset/`: `academic/research/research-schema.json`,
  `finance/10kq/10kq-schema.json`, `finance/credit_agreement/credit_agreement-schema.json`,
  `hiring/resume/resume-schema.json`, and `sport/swimming/swimming-schema.json`.
- Download hashes and keyword-bearing row IDs: [composition audit](json_generation_composition_audit.json).

The audit counts dictionary keys recursively inside schema payloads and includes
unused definitions. It is a transparent syntactic screening step, not a semantic
reachability analysis or an execution result.

## 9. Conditional support: two alternatives

**Status:** A selected for now (2026-11-24); B retained for future evaluation.
Neither is an implemented guarantee. In both,
accepted schemas retain JSON Schema Draft 2020-12 semantics. A condition is a
predicate on the finished instance, not an assignment or a first-match rule.
Generation order is an internal plan choice; unresolved presence is not absence.

| | A: Conservative conditionals | B: Unrestricted conditional composition, AOT |
|---|---|---|
| Conditions | Equality/enum membership on one required field | Arbitrarily nested/interacting conditions over the otherwise supported schema fragment |
| Consequences | Require/forbid designated fields or narrow finite enums | Combine all active requirements, including negated conditions for `else` |
| Interaction policy | Separate groups; affected fields neither control another group nor receive constraints from one | No conditional-chain independence restriction; solve interactions before serving |
| Compilation | Check each branch against base constraints using supported exact checks; reject unhandled combinations | Build a complete decision graph with only feasible transitions and compiled value-hole generators |
| Runtime | Select a controlling value, apply precomputed consequences | Traverse the graph; emit forced values; ask the model at genuine alternatives |
| Cost/risk | Lower coverage; cheap checks only within a precisely defined fragment | Potentially exponential compilation/plan size; no general cheap-compile guarantee |
| Completeness | Reject some feasible schemas; do not prune feasible alternatives within accepted schemas | Preserve all alternatives within the explicitly supported generation domain; never publish a partially explored graph |

Example A: `washed rind -> require wash_frequency_days; otherwise forbid it`,
as in mdonigian `eval-276`. Other base constraints still need checking.
Example rejected by A but targeted by B: `air -> insulated; insulated -> coolant
in {gel,dry_ice}; dry_ice -> ground`. This is a proposal, not a measured coverage claim.

### 9.1 Exact starting restriction for A

- An object-level guard tests one unconditionally required, explicitly finite
  field: Boolean, scalar `enum`, or `const`. Tests use `const`/`enum`; an optional
  `required` in the guard may mention only that same field.
- Branches may require fields, forbid an individual field with
  `not: {required: [field]}`, or constrain designated fields by scalar `const`/`enum`.
  Empty/true branches impose nothing; a false branch makes that controller case
  impossible. Branches do not redefine the controlling field or contain further
  conditional logic. Presence remains distinct from a value constraint.
- Different conditional groups must have disjoint affected fields, and an affected
  field cannot control another group. Multiple rules can read the same controller
  if their targets are disjoint. Separate child objects can have their own groups;
  lexical nesting alone is not rejection.
- Base constraints and external references must not hide coupling. Resolve supported
  static references and combine each branch with ordinary field constraints and
  object closure. Accept only when the existing leaf/shape compiler can exactly
  certify feasibility and independence; otherwise report unsupported. This policy
  does not authorize ignoring dependencies, counts, overlapping key constraints,
  annotations, or the other applicators.
- Enumerate the controller's finite values at compilation, apply the matching
  consequences, remove only proven-impossible values, and retain all feasible
  outcomes. An unrequired/unforbidden field stays optional. An unforced value is
  still a model decision. Runtime consults the completed per-controller plan.

These are engineering restrictions, not claims that every excluded schema is hard.
In particular, optional controllers, string-valued guards and richer branch schemas
may admit inexpensive extensions later. Acyclicity alone is not a correctness test.
Rejecting an unsupported schema is different from declaring it unsatisfiable.

Multiple simultaneous conditional rules combine with **AND**. The OR in
`(P AND T) OR (NOT P AND E)` chooses between the two cases of a *single* rule;
it is not permission to satisfy just one of several applicable rules.

The [2026-11-24 screen](conservative_conditionals_coverage.md) measures this strict
syntax, not complete compiler acceptance. It also shows why the `rind_treatment`
rule in `eval-276` fits while the entire schema does not: its second controller,
`pasteurization_status`, is optional. No coverage claim for the entire schema
follows from the earlier illustrative fragment.

“Unrestricted” here refers to conditional composition, **not full JSON Schema**:
dynamic references remain excluded, recursion follows §15, numeric assertions follow
§17, and regexes are restricted to regular languages. The exact supported
leaf predicates and collection forms must still be specified.

**Interaction with the earlier composition decision:** arbitrary conditionals can
express Boolean composition internally. B therefore gives up the rationale that
rejecting source `allOf`/`anyOf`/`oneOf` interactions removes general Boolean
reasoning. That source restriction stays recorded until explicitly revised;
internal AND/OR/NOT nodes are not themselves a source-keyword violation. Benchmark
schemas combining conditionals through rejected source applicators still need a
separate scope decision. Do not claim their recovery automatically.

## 10. What an AOT compiler would actually build

Historical eager-plan alternative: §13 now selects AOT feasibility with deferred
detailed execution planning. The constraint lowering, example outcomes and safety
obligations below remain relevant; constructing the entire detailed decision graph
before serving is no longer required.

### 10.1 Pipeline and exact conditional lowering

```mermaid
flowchart LR
    S[Schema and declared generation domain] --> N[Resolve static references and normalize]
    N --> C[Exact constraints with shared subexpressions]
    C --> F[AOT feasibility and decision compilation]
    F --> P[Complete plan plus constrained hole generators]
    P --> R[Serving runtime: traverse and emit]
    R --> M[Model: semantic choice or value]
    M --> R
```

For assertion semantics, lower `if P then T else E` to:

```text
(P AND T) OR ((NOT P) AND E)
```

Missing `then`/`else` contributes `true`; without `if`, ignore both. Include the
ordinary constraints outside the conditional. Keep shared predicates as references
in the internal graph rather than repeatedly copying their syntax. Do not flatten
everything eagerly into a list of satisfying assignments.

This Boolean rewrite alone is insufficient with `unevaluatedProperties` or
`unevaluatedItems`: preserve their evaluation annotations or first apply a proven
annotation-elimination transformation. Boolean-equivalent rewrites can have
different annotation effects.

### 10.2 A concrete graph

Take required enum fields and these simultaneous rules (a constructed example,
not a claim of acceptance under the existing source-applicator policy):

```text
delivery  = air | ground
packaging = standard | insulated
coolant   = none | gel | dry_ice

air delivery        -> insulated packaging
standard packaging  -> coolant none
insulated packaging -> coolant gel or dry_ice
dry_ice coolant     -> ground delivery
```

```mermaid
flowchart TD
    D[MODEL: delivery] -->|air| A[EMIT: insulated and gel]
    D -->|ground| P[MODEL: packaging]
    P -->|standard| N[EMIT: coolant none]
    P -->|insulated| C[MODEL: coolant]
    C -->|gel| Z[Finish]
    C -->|dry_ice| Z
    A --> Z
    N --> Z
```

All four valid instances remain available:

| delivery | packaging | coolant |
|---|---|---|
| air | insulated | gel |
| ground | standard | none |
| ground | insulated | gel |
| ground | insulated | dry_ice |

For air, dry ice has already been eliminated during compilation because it would
also require ground. Runtime never discovers this conflict or invokes a solver.
Documentation check (2026-11-24): all 12 enum assignments were validated with
`jsonschema.Draft202012Validator` against a direct schema encoding of the four
rules; exactly the four graph paths above passed. This verifies the illustration,
not an implemented compiler.

### 10.3 Building the graph, rather than finding just one witness

For a finite decision domain, use a fixed field order initially. Let `F` denote
the exact remaining constraints after earlier choices.

```text
compile(F, next_field):
    if F has no completion: return DEAD
    if all fields are handled: return ACCEPT
    for every value v in next_field's domain:
        child = compile(F with next_field=v, following_field)
        retain edge v -> child exactly when child is not DEAD
    share identical residual states / identical continuation nodes
    if only one edge remains: mark that value as deterministic
    otherwise: preserve a model decision
```

SAT can implement the feasibility queries for an exact finite encoding, with
incremental assumptions and cached results. It must not stop at the first witness.
An ordered multi-valued decision diagram (or Boolean encoding using an OBDD) is a
concrete candidate artifact. If all values lead to the same continuation, that
field is **unconstrained**, not forced: retain a model value decision even if the
constraint graph omits its test.

This is a proposed application of [knowledge compilation](https://arxiv.org/abs/1106.1819):
trade offline work and representation size for cheap online operations. With `n`
Boolean choices, an unshared decision tree can have `2^n` leaves. Sharing helps,
but does not guarantee polynomial plan size. Do not equate a fast single SAT query
with fast compilation of every continuation.

### 10.4 Beyond enums: the essential open obligation

Do not enumerate all strings or all JSON documents. Partition values by relevant
tests and compile a constrained generator for each feasible partition. Example:
`code` matching `^VIP-` versus its complement becomes two string languages, with
the selected language enforced while the model fills the string hole. For several
tests, their feasible intersections must be computed AOT; a free Boolean truth
assignment to tests may not correspond to any actual string or object.

The model may choose a named value class and then fill its hole, or the hole's
compiled automaton may determine the class as the value is emitted. Neither
interface may permit a value inconsistent with the chosen continuation.

Arrays, arbitrary property names, counting and uniqueness require their own exact
representations. A finite decision graph over enums does not solve them. Unbounded
collections may require reusable loops and runtime counters, not a finite unrolling;
any constraints making their continuation feasibility expensive must be compiled
away or left explicitly unsupported. No claim of a full-standard AOT solution.

### 10.5 The serving contract

| Plan instruction | Deterministic runtime | Model |
|---|---|---|
| `EMIT` | Serialize a forced field/value with valid escaping and unique object names | No call |
| `CHOOSE` | Supply precomputed safe alternatives, context, prior choices and consequence descriptions; restrict answer to a legal label | Select for semantic suitability |
| `FILL` | Run the precompiled value constraint mechanism | Produce the semantic value within the permitted language |
| `FINISH` | Close the document on a certified accepting path | No call |

Each state stores a decision/field identifier, outgoing labels, successor IDs,
forced emissions, hole-generator IDs and source locations. Cache complete plans
by schema, dialect, compiler version and generation-domain settings. Requests
share immutable plans; each holds its own state and chosen values. Batch ready
`CHOOSE`/`FILL` work at the serving layer and advance deterministic spans between calls.

The model chooses field values or value classes, not arbitrary truth values for
an `if`. Semantic correctness is not guaranteed by structural feasibility. This
interface uses sequential decisions and need not match the distribution or best
answer of a single global-menu prompt.

Target proof obligations: every transition has a completion; all allowed alternatives
remain reachable; every completed path validates; every hole generator obeys its
residual constraints. Model calls and serialization still cost time. Finite-budget
completion additionally needs explicit output bounds and terminating hole generation;
schema satisfiability alone does not establish it. An interrupted compilation produces
no published plan and is not evidence of unsatisfiability or full support.

## 11. What the supplied sources contribute

Review date: 2026-11-24. These are different tools/results, not three equivalent
fully deterministic witness generators. The proposals below are ours.

### 11.1 Witness generation paper

The [supplied DOI](https://doi.org/10.1145/3799416) is *Witness Generation for
Classical JSON Schema*. ACM full text returned HTTP 403; its scope was checked
against the [authors' institution record](https://researchportal.ip-paris.fr/en/publications/witness-generation-for-classical-json-schema/).
Algorithm details below come from the accessible [earlier manuscript](https://arxiv.org/html/2202.12849),
not a claimed line-by-line review of the final journal revision.

That manuscript translates schemas into an algebra, handles negation, prepares
interacting object/array constraints, and constructs witnesses bottom-up. Its
conditional translation shares the guard instead of duplicating it (§5.6).
Object preparation partitions overlapping key patterns; array preparation handles
item and matching-item requirements (§8). It excludes `uniqueItems`; its stated
baseline is Draft-06 with additions including `minContains`/`maxContains`, not full
2020-12. Its witness algorithm does not by itself provide our all-alternatives plan.

### 11.2 Annotation-elimination paper

[2503.11288](https://arxiv.org/html/2503.11288v1) is a **schema-rewriting paper**.
It removes `unevaluatedProperties`/`unevaluatedItems` dependencies using Evaluation
Normal Form and static descriptions of evaluated locations. It proves worst-case
exponential expansion; its reported median rewrite times on three selected collections
are 0.13–0.14 ms. Those are not generation or decision-plan compilation timings.
Its prototype excludes some references and `dependentSchemas` cases. See §§6–7.

### 11.3 JSON Schema Faker: inspect implementation, not just coverage claims

The [website](https://json-schema-faker.js.org/) advertises broad 2020-12 support
and offers seeded randomness. Inspected repository revision:
`92cc30b1f8d6dad904456f72d1fdb80b62651d68`.

[`conditional.ts`](https://github.com/json-schema-faker/json-schema-faker/blob/92cc30b1f8d6dad904456f72d1fdb80b62651d68/src/generators/conditional.ts)
narrows enum/const branches and tries to falsify a guard for `else`.
[`composition.ts`](https://github.com/json-schema-faker/json-schema-faker/blob/92cc30b1f8d6dad904456f72d1fdb80b62651d68/src/generators/composition.ts)
tries branches in seeded order and includes a fallback to the base schema after
conditional failures. This is not our complete AOT feasibility construction.
Source inspection is not a measured invalid-output rate or an exhaustive support audit.

### 11.4 Decisions to borrow, and feature implications

| Proposed borrowing | Features it helps | What we must add / avoid |
|---|---|---|
| Shared algebraic constraint representation from witness-generation work | Conditionals, dependencies, negation | Preserve alternative continuations instead of stopping after one witness |
| Prepare overlapping object/array constraints before generation | `patternProperties`, required keys, `contains`, `minContains`/`maxContains` | Compile choices and hole languages; these features are candidates, not newly implemented support |
| Annotation-aware normalization | `unevaluatedProperties`, `unevaluatedItems` | Measure rewrite expansion separately; preserve all relevant evaluated-location effects |
| Separate value generators and a replaceable choice source, inspired by Faker's organization | Strings, enums, formats and optional fields | Use model decisions under exact constraints; do not treat defaults/examples as assertions or copy fallback-to-base behavior |

`uniqueItems` needs separate analysis; the witness paper does not establish its
support. Dynamic references remain rejected. Numeric assertions follow §17;
recursive generation follows §15. Internal helper
predicates are compiler machinery, not new nonstandard source-schema keywords.

## 12. Next AOT experiment and decision criteria

First implement the finite Boolean/enum conditional slice and compare the complete
plan language against exhaustive validation of small examples. Include dead branches,
overlapping guards, missing fields, nested `else`, and conditional cycles. Then audit
which benchmark guards require richer leaf or structural machinery.

Measure separately: normalization time, feasibility queries, total AOT time,
graph nodes/bytes, runtime transitions and model calls, coverage, conformance,
completion and semantic quality. Compare A and B on original benchmark denominators;
no new coverage numbers are claimed here. Validate outputs independently against
their original schemas and dialects; spot-checking outputs does not prove plan
completeness. No timeout, prefix of AllSAT results, or first successful witness is
silently promoted to a complete compiler result.

## 13. Selected execution split: AOT feasibility, deferred detailed plans

**Selected 2026-11-24.** Separate proving which choices can complete from constructing
the instructions to execute those choices. Do not eagerly expand the entire nested
conditional tree into detailed plans for every fork.

| Phase | Work | Required result |
|---|---|---|
| Ahead of time | Resolve supported schema constraints and feasibility, including interactions across nested regions | A complete feasibility artifact sufficient to identify safe alternatives under earlier commitments, plus reusable plan templates and value constraints |
| Runtime, current layer | Use that artifact to identify safe choices; ask the model for semantic values; execute forced consequences | Only choices with valid continuations are offered |
| Runtime, entering a deeper layer | Instantiate/specialize the selected region's detailed plan using committed values and precomputed information | No SAT/SMT search, witness search, backtracking or new feasibility proof |

```mermaid
flowchart TD
    S[Schema] --> F[AOT: resolve feasibility and prepare shared templates]
    F --> L[Runtime: materialize current layer]
    L --> M[Model chooses among certified alternatives]
    M --> E[Generator emits forced structure and values]
    E --> B{Selected branch has a deeper layer?}
    B -->|Yes| L
    B -->|No| D[Finish current region]
```

### 13.1 The compiler/runtime/model contract

- The compiler must establish more than "this schema has one witness." Its artifact
  must support safe later choices conditioned on the values already committed.
  It may retain shared symbolic information rather than enumerate complete paths.
- The runtime evaluates settled conditions, follows certified transitions, binds
  values into templates, schedules model holes and emits deterministic spans.
  "Plan construction" here means these mechanical operations, not rediscovering
  consistency of a residual schema.
- The model supplies semantic values or alternatives using the prompt and context.
  The generator derives conditional outcomes from those values. Consequences from
  all applicable rules remain mandatory regardless of their textual order.
- Unvisited layers need no detailed execution-plan materialization. Reusable layers
  may be cached by template and the earlier choices relevant to that layer; one
  branch's plan must not be reused under incompatible commitments.

### 13.2 Concrete handoff

For the shipping rules in §10.2, AOT analysis establishes that choosing air forces
insulated packaging and gel, whereas ground allows standard/none or insulated
with gel/dry ice. At runtime:

```text
Layer 0: ask delivery.
  air    -> materialize emissions for insulated + gel; finish.
  ground -> materialize the packaging decision.
              standard  -> emit none; finish.
              insulated -> materialize the gel/dry_ice decision.
```

If air is chosen, the ground branch's detailed instructions are never needed for
that request. Crucially, feasibility of those alternatives was already resolved;
the runtime is not solving which coolant choices are possible.

### 13.3 Boundary of this decision

This avoids mandatory eager **execution-plan expansion**, not necessarily inspecting
deep constraints during AOT feasibility analysis. A deep contradiction must still
be accounted for before an earlier choice is offered. The size and construction
cost of the feasibility artifact remain empirical/theoretical questions; this
split alone does not prove polynomial compilation or compactness for arbitrary
schemas. Runtime work should scale with reached instructions and generated output,
using precomputed constraint machinery rather than general search.

The precise feasibility-artifact representation is not yet implemented or selected.
This records the execution architecture, not automatic acceptance of every nested
conditional or reversal of the separately recorded source-feature restrictions.
The conservative and broader alternatives remain available for coverage decisions.

## 14. Historical deferred discussion: model–generator contract and hole filling

**Historical entry; reopened in §21 after baseline acceptance.** Previously tabled at the user's request, 2026-11-24. Revisit how the deterministic
generator hands control to the model to fill holes, and how control returns.
Earlier `CHOOSE`/`FILL` descriptions illustrate the architecture; they do not
finalize this interface.

Questions to settle later:

- What is a hole: one value, a field, a subtree, or a group of related choices?
- What does the model receive: task context, prior values, surrounding structure,
  allowed alternatives, constraints, and downstream consequences?
- How does the model signal completion and return control to the generator?
- How are constraints and remaining generation budget enforced during hole filling?
- When should related holes be filled jointly versus sequentially, and how are
  model work and deterministic spans scheduled or batched?

No interface or implementation is selected by this entry.

### 14.1 Enum selection and deferred prompt design

Follow-up decision: represent an enum choice as selecting an index. For `n`
currently permitted alternatives, the generator supplies their index-to-value
mapping; the model returns an integer in `[0, n-1]`, and the generator emits the
corresponding JSON value. The options are the feasible alternatives at this point
in the plan, not necessarily every value in the original enum. A singleton can
be emitted deterministically; an empty set is not a model-choice prompt.

Prompting alone does not guarantee a legal index. The local output constraint
must enforce the finite set of permitted integer labels, including multi-digit
indices when needed. This is a small constrained-decoding task, separate from
enforcing the full schema.

**Deferred with the model–generator contract:** workshop how the generator constructs
these prompts, presents option meanings and ordering, includes task context and
downstream consequences, and requests the index. No exact prompt template or
reasoning/output protocol is selected yet.

### 14.2 Empirical design space: prompts versus local decoding constraints

User-requested follow-up: compare strong prompts with local constrained decoding
for value/list holes, including uniqueness. For enum lists, mask taken indices.
For strings, explore exclusion of previously generated decoded values while allowing
new strings sharing their prefixes. Do not confuse preventing exact repeated token
sequences with enforcing JSON-value uniqueness across different escapes.

The prompt/enforcement tradeoff and whole-list handoff remain deferred for empirical
evaluation. Prompt-only behavior cannot carry the same correctness guarantee as
enforced constraints. The [array-constraint audit](array_constraints_coverage.md)
records observed item types, matching requirements and concrete examples to guide
this evaluation; it does not select unrestricted support.

## 15. Selected policy: bounded static-reference recursion

**Selected 2026-11-24.** Support static `$ref` recursion through reusable generation
procedures, subject to the supported constraint fragment and explicit generation
limits. Do not recursively inline the entire reference tree. `$dynamicRef` remains
out of scope. This is a design commitment, not an implemented coverage guarantee.

| Stage | Responsibility |
|---|---|
| Compilation | Resolve static references into a graph; represent recursive groups as reusable procedures, including mutual recursion |
| AOT feasibility | Establish finite completion and safe alternatives under the configured depth and total-size budgets and all applicable constraints |
| Runtime | Instantiate only reached layers, debit budgets, and offer only alternatives certified to fit; no general feasibility search |
| Model | Choose semantic structure and values among the permitted alternatives |

For the Avro example, `generate_type` chooses a primitive or emits an array wrapper
whose `items` calls `generate_type` again. At the expansion limit, only a feasible
primitive alternative remains. An optional recursive child can terminate by omission.
A required recursive child with no finite base case cannot produce a finite witness.
A syntactic base case alone does not prove feasibility: other constraints may exclude it.

Use both a depth limit and a total node/output budget. Depth alone does not bound
branching width or string length. Ensure each productive expansion consumes budget;
reference resolution or same-instance reference cycles must not create unbounded
zero-progress runtime calls. Normalize/resolve such cycles AOT where supported,
otherwise reject explicitly. Exact budget units and artifact representation remain open.

Limits belong to the generation request/configuration, not an implicit rewrite of
JSON Schema semantics. Preserve a certified valid completion after every offered
choice, reserving capacity for mandatory descendants, values and closing structure.
Do not truncate output or substitute null unless the original schema permits it.
Distinguish a proven absence of a finite witness, insufficient budget, and unsupported
analysis. A timeout is not proof of any of these semantic outcomes.

This follows §13: feasibility is settled AOT; detailed execution plans are built
only for reached layers. The feasibility artifact must cover the configured budget
or supported budget range before serving; it is not just one arbitrary witness.
Model calls/value holes also require finite execution limits. Structural completion
within budget does not guarantee that all task-relevant information fits.

For arrays and recursive collections, the intended combination is model-selected
count/shape (or a grouped list hole) within generator-enforced limits. The exact
count/list/shape prompt and handoff remain deferred under §14.

## 16. Alternative preservation and initial object-key restrictions

Selected 2026-11-24: compilation must preserve feasible semantic alternatives
within the supported schema subset and explicit generation limits. It must not
select one convenient witness and silently discard other valid alternatives.
Compact representations and progressive choices are allowed; exhaustive document
enumeration is not required. The primary design targets generation without
retries, repair, or unrelated fallback answers. The model chooses semantics; the generator emits structure and
restricts choices to those with certified feasible continuations.

Reject overlapping `patternProperties` rules applying to the same object. The
strict interpretation audited here also rejects declared `properties` keys that
match a pattern rule. The [key-overlap audit](key_overlap_coverage.md) separates
these cases: 8 cached schemas have local pattern/pattern overlap; another 21 have
declared-key/pattern overlap. The latter extension of the ban is stated explicitly
so it can be reconsidered independently. Do not interpret this as a ban on
reusing patterns at different object locations or on `propertyNames` filtering.

Reject the unsupported schema combination, rather than ignoring a matching rule,
prioritizing a declared property, or removing overlapping keys from the accepted
language. The compiler must check effective rules after supported reference and
composition processing; the audit currently checks explicit local locations only.
Use pairwise regular-language intersection emptiness to establish disjointness,
with a supported and tested regex dialect. Unsupported regex analysis is distinct
from an unsatisfiable schema. Audit resource limits do not define compiler support.

General object-valued `uniqueItems` is deferred. Finite object-valued enums and
the discussed restricted independent-field construction remain candidates, not a
claim of implemented general object uniqueness. Exact array/string eligibility
rules remain adjustable based on testing; the retry-free, alternative-preserving
framework above is the primary contract.

### 16.1 Retrying as an explicitly measured alternative

User clarification, 2026-11-24: retries are permitted in the experimental design
space if their total cost is lower than constructing the exact feasibility graph.
Avoid them wherever practical; one-shot schema conformance remains the primary
value proposition. This relaxes the earlier absolute ban on retries for explicitly
labeled experimental paths, not the requirement that returned results conform.

Compare amortized compilation cost, serving latency, model tokens/work, first-attempt
schema conformance, eventual conformance, semantic quality, and failure rate.
Repeated requests sharing a schema must amortize compilation fairly. Count local
hole/item retries as retries too; do not hide them behind successful document output.
Bound retry work under the generation budget. Exhaustion reports generation failure,
not unsatisfiability, invalid output, or an unrelated precomputed fallback.
Retry-based paths do not have the same successful-completion guarantee as paths
whose continuations are established ahead of time. The final choice between these
paths is empirical and does not silently revise the accepted schema's semantics.

## 17. Numeric assertions are in target scope

User clarification, 2026-11-24: numeric assertions were deferred for discussion,
not intended as a permanent support exclusion. Restore `minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`, and `multipleOf` to the target feature set.
The cumulative scope screen must not reject a schema merely for these keywords.

Compilation combines bounds, respects strict endpoints and integer domains, and
checks whether permitted values/multiples exist within the declared generation
limits. Runtime value generation enforces the resulting domain using constrained
numeric output or indexed selection for suitably small finite domains. Preserve
all feasible values within the limits; do not round an invalid proposal into a
different semantic answer or rely on post-generation validation alone.

Use exact decimal/rational arithmetic for `multipleOf` and boundaries, not binary
floating-point remainder checks. Arithmetic cost depends on numeric representation
length, and valid numeric prefixes still require completion-aware masking. These
are implementation concerns, not a blanket exclusion. Arbitrary compositions of
numeric predicates remain subject to the existing composition/conditional rules.
This records target support, not an implemented numeric generator or a change to
the primary one-shot contract and separately measured retry alternative.

## 18. Historical coverage/cost design-space study (baseline selected in §20)

The [design-space report](schema_support_design_space.md) compares all 64 subsets
of the six recorded exclusion rules and 288 conservative feature profiles on the
cached corpus. It also measures construction of individual pattern DFAs. It does
not measure full compiler or model-serving performance, nor establish a complete
Pareto frontier. The accompanying graph uses explicit artifact/work-size proxies.

The recommendation is to keep the existing hard bans, broaden only isolated local
conditionals, handle a few exact local oneOf constructions including inherited tag
constraints, and use DFA compilation with an explicit representation budget rather
than a tiny regex whitelist. Simple dependencies/static closure/local exclusions
and ordinary tuples are proposed; other interactions remain deferred. Dates and
timestamps deserve format work based on corpus demand; annotations must not be
silently substituted for requested format assertions.

No fixed DFA-state cutoff is selected. The initial no-cap feature screen has
4,101 candidates, 558 excluded and 564 unresolved rows out of 5,223. The
[reference and regex follow-up](schema_review_resolution.md) refines these counts
and identifies remaining implementation obligations. The old 256-state curve is
only a sensitivity experiment, not a support policy.
Combined regex/value/token-mask state costs remain unmeasured. No partial DFA or
truncated alternative set is accepted. Audit timeouts are inconclusive, not scope
decisions. The macro architecture and alternative-preservation contract remain
unchanged; micro-level profile choices remain empirically adjustable.

## 19. Initial support recommendation (adopted in §20)

The [compiler support policy](compiler_support_policy.md) consolidates feature and
combination boundaries, with [unchanged corpus excerpts and valid/invalid
instances](compiler_support_examples.json). This is a recommendation under the
current design-resolution task, not implemented coverage or a claim of completed
feasibility proofs.

The collection refinement supports scalar uniqueness (including integers), finite
explicit enums, and closed acyclic independent-field records with optional fields
and nested records. Variable-length array fields, recursion and cross-field
constraints remain outside that unique-item construction. Whole-record equality
is required; uniqueness of an arbitrarily selected ID field is not equivalent.
One matching predicate per array is supported when matching and nonmatching
domains and their capacities can be constructed exactly. Heterogeneous tuple
interactions remain deferred. Generation-cost feasibility is an additional gate;
distinct-value capacity alone does not guarantee completion under a token budget.

The [combined-policy coverage report](compiler_support_coverage.md) is the final
recommendation for this design pass. It separates feature eligibility from schema
validity, reference packaging, dialect imports and construction certificates.
The remaining construction work is specific: bounded recursive procedures and
exact regex adapters/automata. It does not require further feature decisions from
the user. Counts are not implemented generator acceptance rates.

Safe normalization explicitly includes conjunction-only allOf, nested anyOf,
inherited required discriminator tags and deterministic local assertions filtering
a single choice. It excludes unrestricted joins of choice systems. Source-version
frontends and explicit format assertion profiles are required to compare benchmark
results fairly; never silently reinterpret a source dialect or validator bug.

## 20. Authoritative baseline: selected implementation decisions

**Accepted by the user, 2026-11-24.** This section and the linked
[selected support policy](compiler_support_policy.md) govern initial implementation.
They supersede older tentative or conflicting scope statements in §§2–19. Earlier
alternatives remain research history. “Selected” means implementation requirements,
not implemented support or a completed proof of correctness.

### 20.1 Contract and non-negotiable invariants

For schema S, explicit dialect D and generation limits B, let V(S,D,B) be the JSON
**values** satisfying S within B under the configured output-cost convention.
The compiler must preserve this set within the selected fragment. It may share
plans, normalize constraints and remove proved-infeasible branches. It must not
keep just one convenient witness, truncate an alternative list, or drop an
optional field to avoid an unsupported constraint.

| ID | Required invariant |
|---|---|
| C1 | Every completed document satisfies the original schema in its declared/imported dialect, not merely an approximate grammar. |
| C2 | Every value in V(S,D,B) remains reachable through some permitted sequence of choices. This is reachability, not uniform sampling or a semantic-quality guarantee. |
| C3 | Every offered choice and permitted value-hole continuation retains a valid completion under the remaining limits. A valid prefix alone is insufficient. |
| C4 | Structure and consequences determined by the schema are emitted by the generator. Semantic alternatives and unconstrained semantic content belong to the learned generator. |
| C5 | Runtime does not run general SAT/SMT search, discover witnesses, backtrack over committed semantic choices, or repair invalid generated JSON on the primary path. |
| C6 | Local constrained decoding is permitted and required wherever it supplies the correctness guarantee: finite labels and constrained value/list holes. Prompt-only variants are separate experiments. |
| C7 | Feasibility is established AOT; detailed instructions for deeper layers are instantiated only when reached. |
| C8 | Limits are explicit configuration, not silent schema rewrites. Resource exhaustion and unsupported analysis are not proofs of unsatisfiability. |

A schema-level completion guarantee assumes a functioning model backend and a
compliant finite hole protocol. Transport failure, backend refusal and exhausted
reasoning budgets must be reported separately; they cannot be advertised as valid
completed documents. The precise model-call protocol is reopened in §21.

### 20.2 Inputs, stages and compiler results

The compile request contains the original schema, its dialect or explicit default
(Draft 2020-12), a content-pinned static-reference registry, the selected format
assertion profile, and a versioned generation-limit/cost policy. No implicit remote
fetch occurs during generation. Artifact identity includes all of these inputs
and the compiler version; tokenizer-dependent cost/mask artifacts also bind the
tokenizer version.

Limits must bound recursive expansion, collection/object sizes, string output,
numeric representation, and total output. Numeric representation limits include
exponents where exponential notation is permitted. Per-field ceilings alone do
not replace the total-output bound. Deployment settings supply the numeric limits;
this design selects no universal depth, 256-state regex cap, or 64-option cutoff.
Exact budget units and model-call accounting are part of the §21 interface work;
compilation cannot issue a completion certificate without a defined cost policy.

| Stage | Required operation | Output/gate |
|---|---|---|
| 1. Load | Validate schema structure under the selected dialect; resolve static IDs, anchors and references; detect recursive components | Source locations and resource scopes retained; missing resources diagnosed |
| 2. Normalize | Apply only equivalence-preserving rules below, respecting dialect-specific `$ref` siblings and closure scopes | Constraint graph with provenance; no recursive tree inlining |
| 3. Classify | Match every effective constraint and interaction to a selected construction | Explicit unsupported-feature/combination diagnostic if no rule applies |
| 4. Build domains | Construct exact scalar domains, key languages, finite alternatives, collection partitions and reusable recursive procedures | Complete domain representations; incomplete DFAs are not usable artifacts |
| 5. Prove completion | Establish feasible alternatives, capacities and remaining-cost behavior under B | Feasibility metadata for every runtime operation, including incremental exclusions |
| 6. Lower | Produce shared plan templates and model-choice/hole descriptors | Certified executable artifact; never a source-level keyword-coverage flag alone |

Compiler outcomes are distinct:

- `compiled`: all gates pass and a complete artifact is available.
- `invalid_schema`: invalid for the specified dialect; include its source pointer.
- `missing_dependency` / `unsupported_dialect`: the input contract cannot be resolved.
- `unsupported_feature` / `unsupported_combination`: outside the selected constructions.
- `no_instance_within_limits`: proved empty under B; do not claim global unsatisfiability.
- `unsatisfiable_schema`: only when proved independently of B.
- `construction_unavailable`: in-scope constructor/proof not implemented yet.
- `resource_exhausted` / `internal_error`: compilation did not finish correctly; neither is a semantic result.

Every non-success includes the schema/resource pointer, implicated keyword or
combination, and reason. Do not return a weakened compiled artifact alongside an
error and then use it for the primary evaluation.

### 20.3 Exact choice and conditional lowering rules

**Composition.** After static-reference resolution, apply these rules in order:

1. Eliminate transparent singleton applicators. Flatten conjunction-only `allOf`
   and union-only `anyOf`, or retain an equivalent shared plan. Never flatten
   nested `oneOf` as though it were an ordinary union.
2. Merge deterministic local assertions by intersection. Numeric bounds,
   required-field sets and value constraints are combined, never overwritten.
   Each `additionalProperties` constraint keeps its original declaration scope;
   “union all property names and close the result” is not a valid general rewrite.
3. A single choice may be filtered by deterministic local assertions AOT. This
   creates no Cartesian product of choice systems. Keep every surviving alternative.
4. Permit separate property/item choice plans only after checking that no
   effective rule couples their semantic decisions. Different textual paths alone
   do not prove independence. Generation-budget coupling is handled by the
   completion metadata, not by pretending budgets do not exist.
5. An `anyOf` plan chooses a feasible branch and satisfies it. Other branches need
   not fail. A nested descendant choice is allowed when no separate conjunct
   couples it to another choice. Overlapping union branches must not be converted
   into exclusivity constraints.
6. A `oneOf` plan must prove exactly-one membership. Allowed constructions are:
   disjoint JSON types (remember that integer is included in number); disjoint
   finite values on a required discriminator; explicit finite value domains
   filtered by branch-membership count; exact-one presence among named fields;
   and a single field with disjoint branch value types, with absence evaluated
   exactly. Inherited unconditional `type`/`required` constraints participate in
   these proofs. No general overlapping-object branch subtraction is selected.
7. If a remaining combination requires joining several choice systems beyond
   these rules, reject it. Do not invoke a general solver or silently serialize a
   coupled problem into independent model prompts.

**Conditionals.** The accepted guard tests one property's `const`/`enum` against
an unconditional finite scalar domain (`enum`, `const`, or boolean). The property
may be optional; absence is an explicit case. Evaluate the original guard for
that case: `properties` alone does not imply presence, while `required` does.

Accepted consequences are boolean schemas or local object assertions using
`required`, `properties`, object `type`, and a single-field exclusion
`not: {"required": ["field"]}`. Consequence value domains may use types, finite
values, numeric bounds/multiples, lengths, and nested local property assertions.
Do not infer permission for arbitrary applicators or another same-instance
conditional inside these consequences.

No consequence may alter its controller. Multiple active conditionals must have
disjoint affected targets and must not affect each other's controllers. Repeated
conditions on the same controller may share its finite dispatch table when their
targets are disjoint. Check base constraints and all applicable consequences
jointly AOT. Rules at different child-instance locations may recur independently;
there is no top-down override semantics. The model selects controller values;
the generator evaluates guards and applies every mandatory consequence.

**Presence dependencies.** `dependentRequired` is a presence-implication graph.
`dependentSchemas` is initially accepted only when reducible to these required-key
implications. Compute strongly connected groups and transitive closure AOT; cycles
alone are not unsupported. A trigger with an impossible forced field is disabled.
The subsystem cannot combine with exclusions, conditional/controller rewrites,
interacting alternatives, or min/max property-count constraints in the initial
construction. Model selection of a trigger activates its entire closure.

**Negation.** Support finite value exclusions and a forbidden named field. Arbitrary
object/array complements and negated choice systems remain unsupported.

### 20.4 Value, key and collection kernels

| Kernel | Implementation requirement |
|---|---|
| Boolean schemas / omitted type | `true` admits every JSON value within limits; `false` has an empty domain. Type-specific keywords do not imply a type: `properties` alone must not force an object, nor numeric bounds force a number. Preserve all applicable type alternatives. |
| Scalar types / finite values | Use JSON equality, distinguishing booleans from numbers and equating numerically equal number representations. Filter every enum/const candidate against sibling assertions. Finite object/array enum values are allowed. |
| Numbers | Exact decimal/rational arithmetic for bounds and multiples. Check representable values and completion within limits; floating-point remainder tests are not authoritative. |
| Strings | Regular-language automata plus length/cost metadata. Initial syntax excludes backreferences and lookaround. Preserve unanchored search semantics, Unicode/escape semantics and code-point lengths; do not silently use Python regex semantics. Internal anchors/word boundaries require a correct adapter, not a smaller accepted language. |
| Object keys | Named and generated keys are unique within an object. Apply `propertyNames`; dispatch named keys, disjoint pattern keys and additional keys with exact semantics. Check effective pattern intersections AOT, including declared-key/pattern overlap. Reject overlap even if the values happen to be compatible. Count every emitted property. |
| Required undeclared key | Use the applicable pattern/additional-property constraints. If closure forbids the key, the corresponding domain is empty—not permission to invent a declaration or omit the requirement. |
| Ordinary arrays / tuples | Support homogeneous `items`, positional `prefixItems`, and min/max counts under deployment limits. Additional positional items obey `items`. Defer heterogeneous tuple combinations with uniqueness or matching predicates. |
| Unique arrays | Permit scalar domains, finite explicit enums, and closed acyclic independent-field records. Optional fields and nested closed records are allowed. Arrays, recursion, dependencies, conditionals or cross-field constraints inside the record construction are not. A finite explicit enum is the exception because candidates are enumerated in the input. |
| Matching items | One `contains` predicate per array, with supported scalar predicates or a local scalar-field test on a supported item. Construct both matching and nonmatching domains. Preserve all feasible counts, item orders and values. Multiple interacting predicates are out. |

For uniqueness, exclude previously emitted **whole JSON values**, using a
canonical equality representation and an exclusion trie or equivalent exact domain
structure. Do not exclude a reused ID field or all strings sharing an emitted
string's prefix. A hashset can detect duplicates; detection alone is not a
one-shot construction. Optional absence differs from null and from an empty object.

For a selected array length n and match count k, require the count bounds plus
`k <= capacity(matching)` and `n-k <= capacity(nonmatching)` when uniqueness applies.
When a positive number of values is needed from a domain, that domain must be
nonempty. Respect the default `contains` minimum of one when `minContains` is
absent. Without `contains`, `minContains`/`maxContains` impose no matching rule.
Do not force all matches to the beginning or emit filler values without model
semantic input. The same feasibility checks apply inside a jointly generated list.

All capacities must be combined with output-cost feasibility. Knowing that enough
distinct values exist does not prove that they fit in the remaining budget. AOT
may compile a parametric update procedure for unseen-value exclusions; it need
not enumerate every possible runtime hashset. Runtime executes that certified
procedure, rather than launching a new general feasibility search.

### 20.5 Recursion, closure, formats and dialects

- **Recursion:** build reusable procedures for static reference components,
  including mutual recursion. Every productive recursive expansion consumes a
  bounded structural resource. Establish feasible exits under all constraints
  and total-output limits AOT. Remove transparent alias cycles where equivalent;
  reject unhandled zero-progress cycles. A required recursive child with no finite
  completion cannot compile successfully. Never force null or omit a required
  child to terminate. No dynamic references or legacy dynamic recursive references.
- **Closure:** lower `unevaluatedProperties`/`unevaluatedItems` only when their
  evaluated-key/position sets can be determined statically and an exact positional
  or key plan constructed. Branch-dependent annotation propagation is deferred.
  Never substitute `additionalProperties`/`items` by keyword-name analogy.
- **Formats:** annotation semantics are the default. The initial explicit assertion
  targets are date, time, date-time, duration, UUID, IPv4, IPv6, hostname, email,
  URI and URI-reference. A declared assertion needs its exact constructor/checker;
  an unavailable adapter yields `construction_unavailable`, not silent annotation.
  Other asserted formats are outside the baseline. Do not claim complete
  Format-Assertion vocabulary support from this partial profile.
- **Content/descriptive metadata:** retain standard annotation behavior. `default`
  does not supply a mandatory value; `description` may inform semantics but is not
  an added validation assertion. Content annotations are not automatic decoding
  or validation of embedded documents.
- **Dialects (revised 2026-11-26):** Draft 2020-12 is the sole active target.
  Archive other declared dialects, unversioned/custom declarations and mixed-dialect
  cases. Missing declarations use the existing explicit 2020-12 application default.
  Legacy adapters and portable-common compatibility are deferred, not MVP completion
  obligations. Preserve historical code/results; do not silently relabel schemas.
  See [the 5,223-row scope audit](draft202012_scope_audit.md).
  A schema originating in another draft may be reused if its relevant semantics
  are demonstrably identical under 2020-12, without adding a legacy execution path.
  Its declared version alone is not proof of compatibility; no silent relabeling.
  Do not spend MVP effort on compatibility audits, adapters or version-specific
  behavior. Existing archived cases stay archived until a concrete, justified
  case is explicitly reintroduced. See §24.3.

### 20.6 Executable artifact and serving invariants

The artifact must contain the following logical components. Their concrete class
names/storage format are implementation details, not additional feature decisions.

| Component | Required contents |
|---|---|
| Provenance | Original resource hashes, dialect/profile/limit versions, and source pointers for each lowered constraint |
| Value domains | Exact membership, available-choice representation, completion/cost metadata, and supported exclusion-update operations |
| Choice descriptors | Stable alternative identities, domain/branch meaning, source descriptions, forced consequences, and feasible continuation references |
| Structural templates | Object slots, key dispatch, array/tuple regions, counters, and forced literals/delimiters |
| Recursive procedures | Reference-component entry points, budget consumption and bounded-productivity metadata |
| Feasibility artifact | The information needed to certify each offered alternative or hole continuation under current commitments and remaining limits |

Logical plan operations are deterministic emission, semantic choice, constrained
value/list filling, predicate dispatch, collection iteration and recursive calls.
A `CHOOSE` or `FILL` operation describes what the runtime needs; its prompt encoding
and model return format are governed by §21, not by an assumed chat API.

Runtime advances deterministic operations until it reaches semantic work, issues
only certified work, accepts a completed constrained response, updates commitments
and counters, and resumes. It may instantiate the next reached template. It may
not recompile an arbitrary residual schema after the model makes a choice.

Every dynamic operation must specify: input state, permitted transitions, exact
state updates, and the preserved completion invariant. For example, accepting an
array item updates remaining length, match quota, equality exclusions and output
budget together. Observing an invariant violation is an internal failure, not a
reason to silently retry or substitute a witness.

### 20.7 Implementation acceptance criteria

Before exposing a constructor as `compiled`, verify:

1. Original-schema validation of completed outputs using the appropriate dialect
   and explicit format settings; test valid and invalid separating examples.
2. Rejection with source-local diagnostics for excluded combinations.
3. Exhaustive comparison on small finite domains: no invalid values admitted and
   no valid alternatives removed. Include optional absence, overlapping `anyOf`,
   exactly-one membership, numeric equality and alternate string escapes.
4. Completion under tight limits, including remaining output after each choice,
   recursive stopping cases and uniqueness/matching capacity exhaustion.
5. Reference/import equivalence on the supported dialect fixtures, not merely
   successful reference lookup or compilation of an approximate grammar.
6. First-attempt conformance, completion, semantic quality and AOT/runtime cost
   measured separately. Count local retries as retries in the alternative experiment.

The accepted baseline's [coverage table](compiler_support_coverage.md) remains a
feature screen. It does not replace these gates or certify the unimplemented
recursive/regex constructors.

## 21. Model–generator interaction: reopened discussion

**Reopened by the user, 2026-11-24.** The compiler baseline in §20 is selected.
The following records the initial reopened discussion; §22 records the subsequently
selected interface experiments and narrowed questions. Older illustrative protocols
are not automatically adopted.

### 21.1 Already selected

| Decision | Binding consequence |
|---|---|
| Preserve an existing learned model and its reasoning ability | No training from scratch or newly trained classification head is required by the baseline. The compiler is model-architecture-independent. |
| Model owns semantic choices | A validator or deterministic witness builder must not pick a convenient semantic answer. The model receives the original task/context, not just a schema satisfiability exercise. |
| Generator owns forced structure | The model need not re-emit known field names, constants or conditional consequences. |
| Enum/finite-choice index protocol | For n feasible alternatives, map indices `0..n-1` to stable alternative identities; constrain the response to a legal index. Singletons are deterministic, and empty sets are never prompted. |
| Constrained decoding is local | Use it for choice labels and value/list constraints. A strong prompt alone cannot supply the conformance guarantee. |
| Whole-list generation is a preferred path | Avoid requiring one model invocation per item. The generator still enforces count, item-domain, uniqueness/matching and completion constraints when a list is one hole. Exact eligibility/grouping is an interface decision below. |
| Structural limits are mandatory | Model-selected count/shape stays within certified limits; asking the model for a count does not replace those limits. |
| Semantically coupled decisions must remain visible | Do not silently present a coupled choice as unrelated prompts. Alternative reachability does not establish that sequential prompting preserves the model's joint preference distribution. |
| Serving integration | Batch ready model work and process deterministic spans outside model generation. The batching unit and sequence/context handling are still to be selected. |
| Primary path has no repair/retry loop | Retain bounded retries only as a separately labeled and measured experimental alternative. |

### 21.2 Original discussion agenda (updated by §22)

1. **The decision packet:** how much original context, committed output, alternative
   meaning and downstream consequences does each model call see? How are schema
   descriptions separated from instructions and user/source data?
2. **Reasoning and return control:** separate reasoning from the constrained final
   answer; define the handoff boundary, termination signal and independent budgets.
3. **Hole granularity:** scalar vs grouped fields vs whole list; when count selection
   and list filling are one operation or two. Decide how related choices remain
   jointly meaningful without enumerating all possible documents.
4. **Context continuity and scheduling:** reuse one ongoing model context or issue
   self-contained calls; decide how compiler-inserted structure becomes visible to
   subsequent model work, and how ready work is batched.
5. **Failure/accounting protocol:** backend refusal/interruption, reasoning-budget
   exhaustion, and exact cost units. Define which guarantee applies to successful
   backend execution versus request-level operational failure.

These questions affect semantic quality and performance as well as the interface.
Do not preselect answers in the schema compiler. Preserve the structured choice,
consequence, provenance and hole metadata in §20.6 so these alternatives can be
implemented and compared without changing the supported schema language.

## 22. Selected model–generator interface experiments and scheduling policy

**User decisions, 2026-11-24:** generate hole questions deterministically from
subschema/decision types; augment with supplied descriptions; implement and compare
all three interfaces; treat prompt/response engineering and reasoning level as
experimental parameters; let the generator consume only final answers; preserve
future parallel hole filling (subsequently moved out of v1 into §24). The latest user decision requires dependency order only (§22.5); schema source order is not a scheduling requirement.

This section updates §21. Question rendering, interface comparison and reasoning
controls are no longer wholly unspecified. Exact backend encodings, rich-hole
packing and context pruning remain experimental choices. §23 now fixes the serial
runtime and failure protocol; §24 defers parallel execution and the alternative learned backend.

### 22.1 One model-independent request, three interfaces

The compiler emits a typed `HoleSpec`; runtime binds a `HoleRequest` for the current
plan instance. Natural-language wording is an adapter output, not the compiler's
only representation. Compile templates AOT; bind context, earlier commitments and
currently feasible choices at runtime. This lets a future learned model consume
structured inputs without parsing an English question or emitting an index as text.

| Request component | Required information |
|---|---|
| Identity | Request/plan instance ID, stable decision ID, output location and state version |
| Meaning | Task, source-context references, field/decision kind, supplied descriptions and source provenance |
| Commitments | Relevant committed values, explicit absent values where relevant, and their identities |
| Answer domain | Exact domain handle, feasible option IDs/index mapping or value/list constraints |
| Consequences | Compiler-derived forced effects and branch requirements, without invented application facts |
| Protocol | Expected final-answer type, adapter/interface version, answer completion event, output/reasoning limits |
| Scheduling | Read dependencies, output write locations, shared constraint state and budget requirements |

Selected default question rendering:

```text
Decision: /shipping/method
Task/context: [original request and source material]
Already decided: destination = Boston; contents = fragile glassware

Question: Select one listed option for "/shipping/method" that satisfies the task.

0: Ground — [supplied delivery estimate]
1: Air — [supplied delivery estimate]; insulated packaging required

Answer: one option index.
```

Do not invent “delivery tomorrow” or other business facts from an enum name.
Descriptions augment names, constraints and task context; they do not override
validation rules. Keep source data/descriptions distinguishable from the trusted
protocol instructions. With no description, use a neutral field/path-based question
instead of manufacturing a meaning for an opaque field name.

The template dispatch is deterministic and versioned:

| Hole kind | Question intent | Final answer |
|---|---|---|
| Explicit finite alternatives | Select the alternative that best satisfies the task; show meanings and consequences | Option index mapped to a stable alternative ID |
| Optional presence | Whether the field/group should be included for this task | Include/omit choice; omit is not null |
| Scalar | Supply the value for the named field using task/source information | One typed value under the declared codec |
| Simple homogeneous list | Supply the requested list with applicable count and item constraints | One complete list |
| Grouped related values | Supply values jointly for the named group | A specified tuple/record of values; deterministic wrappers remain generator-owned where possible |

Implement these adapter variants over the same logical requests:

1. **Question–answer:** the explicit template above.
2. **Prefix/hole completion:** show a clearly marked hole in the surrounding
   committed structure, retaining task context and the same answer domain.
3. **Direct selection / typed request:** present the structured decision and
   alternatives without requiring a natural-language question. The categorical
   adapter returns/scores option identities; a future model may implement this
   natively. For current LLM experiments, finite-option scoring or an index-only
   structured prompt are implementations to compare. Do not train a new head just
   to make this baseline work.

Direct finite-option scoring is applicable to finite-choice holes, not arbitrary
strings. Compare all three on that common subset. For open-ended values, declare
the adapter's value-generation mechanism or an explicit fallback; do not claim a
categorical scorer fills those holes. Never enumerate every bounded string or
record just because the bounded domain is mathematically finite.

Record prompt template, response codec, option order, interface and model settings
in each experiment. The schema's accepted language and feasibility artifact do not
change when a renderer changes. The renderer may not omit feasible options to fit
a prompt; unsupported interface capacity is a reported interface failure or calls
for another exact representation.

### 22.2 Final answers, EOS and reasoning

**Yes: native EOS/end-of-turn is the preferred completion signal when the backend
provides it.** The adapter maps the backend's terminal signal to `AnswerComplete`.
Do not assume every model uses the same token ID or that the visible characters
`<EOS>` are the native stop token. Ending a hole is not ending the overall document.

- Reasoning on/off and supported reasoning effort/budget are experiment settings.
  Preserve the model's reasoning capability. The generator commits only the final
  answer; reasoning text is not JSON data and cannot change prior commitments.
- The backend adapter identifies the final-answer boundary. Apply answer constraints
  to that segment, not to an exposed reasoning segment. If a backend cannot expose
  or control this boundary, record the capability limitation rather than pretending
  to run the same experiment.
- In the constrained arm, permit termination only at an accepting, budget-safe
  endpoint. A completed index `1` may still extend to `10`; a number `2` may extend
  to `25`. Allow the model to choose termination or a permitted continuation.
  Do not stop at the first parseable prefix.
- In the unrestricted arm, use the same protocol and terminal event but no answer
  validity mask. Early EOS, malformed answers and budget-truncated answers are
  failures, not silently repaired or accepted partial answers.
- Forced termination because of a hard limit is logged separately. It is a successful
  answer only when the final payload satisfies the complete answer contract. A
  refusal or incomplete answer cannot be mapped to a convenient enum option.
- Finite labels may span multiple tokens. If scoring alternatives, score the complete
  label and its termination under the chosen protocol, not only its first token.
  Index ordering/tokenization bias is measured, including controlled permutations.

The host attaches request identity and state version; the model need only generate
the answer payload. The adapter parses it to a typed response. Commit exactly once,
only to the request's current plan instance and allowed write locations. Invalid,
stale, duplicated or mismatched results are diagnosed, not guessed into place.
Parser/validator checks are a guard against implementation failures and an experiment
measurement; they do not turn a retry/repair loop into one-shot generation.

### 22.3 Hole size: selected direction and tunable boundaries

The user prefers trusting models with simple lists and avoiding n calls for n
items. **Implement whole-list holes for simple homogeneous scalar/enum lists.**
Prompt-only list generation is an important experimental arm; it does not inherit
the constrained arm's formal conformance guarantee.

Use the following grouping criteria rather than a universal “one field = one call”:

| Criterion | Effect on grouping |
|---|---|
| Semantic coherence | Prefer grouping values that describe one entity or must form a coherent list, even when the schema does not connect them |
| Structural richness | Nested records, conditional item shapes and recursive items favor generator-managed structure with smaller/grouped value holes initially |
| Exact constraint kernel | A grouped hole is eligible only when its entire domain, exclusions, counters and completion behavior can be enforced exactly |
| Shared uniqueness or matching quota | Keep a joint list operation or shared serial state; independently valid items need not form a valid list |
| Context and call overhead | Measure repeated prefill/call overhead against larger prompt/output sizes; neither maximal fragmentation nor maximal grouping is assumed best |
| Remaining budget | Grouping may not bypass total-output accounting or reserve costs that silently remove feasible answers |

For richer record lists, the initial recommendation is deterministic item structure
plus semantically coherent value groups; whole-rich-list generation is an additional
experiment only where a supported kernel exists. Do not fall back to compiling the
entire original schema into a monolithic grammar merely to support a larger hole.

Count-first versus joint count-and-list generation is tunable. A count-first path
must expose all certified feasible counts and then enforce the chosen count. A joint
list path determines count by completion under the same limits. Neither path may
force the minimum-length list or choose filler items for convenience. Both paths
must satisfy the same alternative-preservation contract, although their induced
model distributions may differ.

### 22.4 Serial prerequisites; parallel filling deferred

Superseded by §§23–24: v1 has one active hole per document. Retain only the
prerequisites needed to schedule that serial plan. Full task/source context is the
reference setting; semantic context cannot be inferred solely from JSON Schema.
Parallel scheduling, shared-resource concurrency and alternative learned models are
future directions, not baseline implementation requirements.

### 22.5 Dependency order without changing JSON Schema semantics

**Accepted user decision:** respect dependencies, not schema source order. Any
serial topological order is valid once controller values and explicit semantic
prerequisites are committed. Structural dependencies come from the compiler;
semantic dependencies not expressed by the schema require task metadata/grouping.

For reproducibility, the proposed initial tie-break among ready holes is stable
compiler decision ID. Log/version the scheduling policy. Source order may be an
experimental tie-break, never a validation rule. Independently ready questions can
still produce different model answer distributions when reordered; dependency
independence does not imply statistical independence or equal semantic quality.

Example: decide shipping method before address when address requirements depend
on method, even if address appears first in `properties`. Serialization order is
separate. Array element order remains significant. Do not interpret keywords as
imperative assignments or introduce “later rule wins.” See
[Core §4.2.1](https://json-schema.org/draft/2020-12/json-schema-core#section-4.2.1)
and [Core §10.2](https://json-schema.org/draft/2020-12/json-schema-core#section-10.2).

### 22.6 Experiments and observability

Keep the following axes independently configurable where the backend permits:
interface, prompt/description rendering, reasoning on/off/effort, hole granularity,
count-first/joint-list, full/pruned context, option order, constrained/unrestricted
answers. Serial scheduling is fixed for v1; parallelism is deferred. Use controlled comparisons before a large
factorial study so changes in prompt and reasoning are not attributed to masking.

For the decoding comparison, keep the prompt, answer encoding, available context,
reasoning treatment, limits and terminal protocol matched. Capture the distribution
before masking at a fixed temperature, with truncation such as top-k/top-p accounted
for separately. For allowed tokens A at a given prefix, removed mass is
`1 - sum(p(token) for token in A)`. Include EOS/termination interventions. Report
answer-token measurements separately from reasoning tokens.

Log pre-mask probabilities on the constrained trajectory; optionally apply a shadow
mask to valid prefixes in the unrestricted run. Once prefixes differ, do not call
token-position comparisons matched-prefix comparisons. Missing full-vocabulary
logits mean exact removed mass is unavailable, not zero. Local removed mass is not
semantic-quality loss or the global probability of generating a valid document.

Measure semantic quality, first-attempt validity, successful completion, omitted
information, model-call count, input/output/reasoning tokens, latency, throughput,
and AOT/runtime overhead. Report the applicability of each interface, refusals,
truncations and failures. Do not discard failed unrestricted samples or hide repairs.
Record every request's rendered prompt, permitted domain/state version, final answer,
termination reason, adapter/experiment settings and committed effect, subject to
normal data-handling constraints.

The user selected failure when the source cannot support a requested answer.
§23 specifies evidence modes, error frames/codes, provenance and whole-request
failure without repair. This is no longer merely an optional abstention proposal.

### 22.7 Remaining questions, now narrowed

The open choices are empirical/interface details, not a new schema-support debate:

1. Exact response codecs for scalar/list/group holes and backend capability mapping.
2. The rich-list/grouping boundary and whether semantically linked fields share one call.
3. Full-context versus dependency-pruned prompts, including application-supplied
   semantic dependencies and how to evaluate semantic independence.
4. Count-first versus joint list generation; ongoing versus self-contained model context.
5. Exact budget units. Parallel resource allocation and alternative learned fillers
   are deferred to §24. Evidence failure handling is specified in §23.

Source-order-ready scheduling is the recommended default; order-dependent validation
is not adopted. No new model training is required to implement the three interface
experiments. Future native selection/value models replace the adapter/backend while
the request/response, feasibility and commit contracts stay intact.

## 23. Serial runtime and explicit failure contract

**Selected 2026-11-24:** one active model hole per document. Parallel hole filling
and a replacement learned hole-filler are future directions (§24), not v1
implementation requirements. Serving may still batch ready work from different
requests; this does not create concurrent holes inside one document.

The three interface experiments remain LLM interfaces: question answering, prefix
completion and direct finite-option selection/scoring. V1 requires neither a new
learned backend nor training. The typed compiler/runtime boundary remains useful
without implementing an abstract backend ecosystem now.

### 23.1 Order and the serial state machine

Use dependency order only, with a versioned deterministic tie-break among ready
holes (§22.5). “Ready” requires committed controller values and explicit semantic
prerequisites. Derive structural prerequisites from the compiled schema;
application-supplied semantic prerequisites/grouping are separate task metadata,
not inferred perfectly from JSON Schema.

Do not walk keywords as imperative assignments. Evaluate all applicable schema
constraints. A later assertion does not overwrite an earlier assertion. Resolve
these combinations AOT rather than committing a value and discovering a later rule.
Decision order, textual key serialization order, and schema validity are distinct.

```text
LOAD/COMPILE -> ADVANCE_DETERMINISTIC -> PREPARE_HOLE -> WAIT_FINAL
                   ^                                     |
                   |                              PARSE_FINAL
                   |                                     |
                   +----------- COMMIT_HOLE <--- CHECK_HOLE
                                             |
                    all required work done -> FINALIZE -> SUCCESS

Any error -> FAILED (terminal; no automatic retry or repair)
```

- `ADVANCE_DETERMINISTIC`: emit/buffer forced structure, bind known consequences
  and select the earliest ready hole. Do not synthesize semantic filler values.
- `PREPARE_HOLE`: freeze the current request/state version, task/source context,
  domain, index mapping, output budget and error protocol. One outstanding hole only.
- `WAIT_FINAL`: reasoning may occur according to the experimental setting. Only
  the final-answer stream is a candidate value. Native end-of-answer/EOS terminates
  the response; a token-limit or transport stop has a different outcome.
- `PARSE_FINAL`: recognize native refusal/transport outcomes first; otherwise parse
  the exact success or failure frame below. Do not extract the first number from
  prose, fix malformed JSON, or interpret an unknown label as the nearest option.
- `CHECK_HOLE`: check exact framing/type/domain, selected-option identity and the
  compiled continuation invariant. Check evidence provenance where deterministic
  task-specific checks exist. A model claim is not a universal evidence proof.
- `COMMIT_HOLE`: atomically bind the typed answer and update counters/exclusions/
  budgets. A list or grouped hole commits all its values together, never a prefix.
- `FINALIZE`: the complete document is available only after every required operation
  succeeds. Use an independent schema validator as an end-to-end oracle in tests
  and experiments; production hot-path certification remains an implementation gate.

V1 buffers the document until success. Earlier committed holes are internal state,
not an already successful partial response. On failure, discard that state as an
answer; preserve it only in explicitly labeled diagnostics. No successful JSON
payload, partial list, or substituted witness accompanies an error response.

### 23.2 Evidence policy: fail, do not guess

For source-grounded extraction/selection, answer only with facts supported by the
supplied task, source and approved application metadata. Inference/derivation is
allowed only as the task permits it. Creative tasks deliberately authorize creation;
lack of a verbatim source value is not itself failure in that task mode.

The selected default is strict: a requested fact that cannot be supported fails
the request. Optionality or nullable schema types alone do not authorize quietly
hiding a requested missing fact. An explicit task rule such as “use null for missing
values” or “omit unknown optional fields” can authorize that representation, provided
it also satisfies the schema. Do not invent an `unknown` enum member.

Four distinct evidence/domain failures:

| Code | Meaning | Example |
|---|---|---|
| `EVIDENCE_MISSING` | Required information for this requested answer is absent | Source gives Boston but no full street address |
| `EVIDENCE_AMBIGUOUS` | Several supported answers remain and the task supplies no resolution rule | Two conflicting billing addresses, with no authoritative/current one identified |
| `SOURCE_SCHEMA_CONFLICT` | The source/task demands an answer excluded by the original schema | Source explicitly says EUR; schema permits only USD/GBP; conversion is forbidden |

| `ANSWER_OUTSIDE_LIMITS` | The task-correct answer fits the schema but exceeds declared generation limits | Exact supplied address has 80 characters; schema permits 120, deployment limit is 50 |

A schema can be satisfiable in all four cases. Schema compilation alone cannot
establish which semantic answers a natural-language source supports. The model
can report these codes; deterministic checks can also establish particular cases
when trusted structured evidence is available. Record who reported the failure.
Do not describe a model-reported missing fact as a formal proof of absence, or
claim constrained decoding prevents unsupported factual answers. Evaluate false
abstentions and unsupported-but-schema-valid answers separately.

**Forced values also need correct provenance.** A schema `const` or singleton enum
proves that the output value is required, not that a source document contains that
fact. Protocol constants and consequences derived from an already accepted schema
choice may be emitted directly. Source-bound fixed facts (for example a fixed invoice
ID in an extraction task) require compatibility checking before commitment.

Use trusted structured evidence for a deterministic check when available. Otherwise
issue a `CHECK_EVIDENCE` request: show the fixed fact(s), task and source; success is
index `0` meaning compatible, with the same failure routes as other holes. It does
not let the model change the constant. Group such checks where appropriate and count
the calls/tokens. Application evidence metadata identifies source-bound facts; in a
strict extraction task, do not assume an unclassified fixed business value is merely
a protocol label. JSON Schema alone cannot establish that distinction. A model's
confirmation still is not a formal factuality proof. The invoice walkthrough includes
this gate so a deterministic constant is not silently treated as verified evidence.

### 23.3 Precise v1 response frames

This is the initial experimental codec, version `serial-hole-v1`; the logical
request/error meanings remain stable when prompt or codec experiments change.

**Success:** exactly one JSON value followed by the backend completion event.
Finite-choice success is a JSON integer index, such as `1`. String values are quoted
JSON strings. Simple enum-list success is a JSON list of indices; the generator
maps them to semantic values. Grouped-value success follows the declared tuple
codec. Allow only specified surrounding JSON whitespace, not Markdown fences/prose.

**Semantic failure:** a raw line-feed byte followed by
`!FAIL CODE`, optionally followed by ` SLOT`, then the backend completion event.
The leading line feed is a framing character, not the two literal characters
backslash and n. Examples shown with escapes for readability:

```text
\n!FAIL EVIDENCE_MISSING
\n!FAIL EVIDENCE_MISSING 2
\n!FAIL EVIDENCE_AMBIGUOUS
\n!FAIL SOURCE_SCHEMA_CONFLICT
\n!FAIL ANSWER_OUTSIDE_LIMITS
\n!FAIL MODEL_REFUSED
```

The model-emittable code set is exactly the five codes above. `SLOT` is an integer
in the request's finite failure-slot mapping; omit it to identify the whole current
hole. For a line tuple `[quantity, sku_index, unit_price]`, slot 2 identifies the
price. The host—not the model—attaches request IDs, full instance paths, source
schema locations and standardized messages. No free-text error explanation is
required in the constrained protocol.

Permit this abort frame from the start or after a partial answer. The entire
preceding draft is discarded when a complete abort frame is recognized. Why this
framing is unambiguous: raw line-feed plus `!FAIL` cannot occur in a valid JSON value
outside a string, and a raw line feed is forbidden inside a JSON string. A legitimate
string containing a newline and that text uses a JSON escape and is not an abort.
Recognize the marker on the raw final-answer stream, before JSON unescaping.

In the constrained arm, the response language is the union of the exact success
language and these control-plane abort paths. Maintain the failure-completion
budget as well as the success-completion budget. EOS may follow a complete failure
frame; a truncated marker is not a semantic-failure report. Masks must not remove
the error route and force a supported-looking but factually wrong answer.

In the unrestricted arm, request the identical frames without the validity mask.
Wrong labels, prose, trailing junk, unknown error codes and malformed slot IDs are
`MODEL_OUTPUT_INVALID`; do not repair them. Failure routes do not count as successful
schema completion. Record their probability mass separately from successful-answer
mass so the new route does not conceal forced-answer distortion.

Native backend refusal maps to `MODEL_REFUSED` even without this textual frame.
A transport disconnect or exhausted hard budget does not become evidence failure.
The codec is a protocol design, not an already implemented backend feature.

### 23.4 Error codes and host behavior

The request envelope is separate from the user's schema:

```json
{
  "status": "error",
  "error": {
    "code": "EVIDENCE_MISSING",
    "stage": "hole",
    "request_id": "req-17",
    "hole_id": "lines-1",
    "instance_path": "/lines/1/unit_price",
    "schema_path": "#/properties/lines/items/properties/unit_price",
    "reported_by": "model",
    "evidence_verified": false,
    "retryable": false
  }
}
```

Use `{"status":"ok","output":...}` only for a complete conforming document.
`instance_path`/`hole_id` may be absent for compile-stage errors. Evidence verification
means a specific deterministic task check succeeded, not merely that JSON validated.
Client-facing errors do not include an untrusted model explanation as authoritative.

| Code | Origin / condition | Automatic v1 action |
|---|---|---|
| `INVALID_SCHEMA` | Schema violates its specified dialect | Fail before generation |
| `UNSUPPORTED_DIALECT` | No pinned/verified dialect adapter | Fail before generation |
| `MISSING_DEPENDENCY` | Static reference resource or target unavailable | Fail before generation |
| `UNSUPPORTED_FEATURE` | Keyword/domain outside selected scope | Fail before generation |
| `UNSUPPORTED_COMBINATION` | Interaction outside selected constructors | Fail before generation |
| `UNSATISFIABLE_SCHEMA` | Proven no schema witness independently of limits | Fail before generation |
| `NO_INSTANCE_WITHIN_LIMITS` | Proven no completion under configured limits | Fail before generation; not global unsatisfiability |
| `CONSTRUCTION_UNAVAILABLE` | In-scope constructor/certificate not implemented | Fail before generation |
| `COMPILE_RESOURCE_EXHAUSTED` | Compilation could not finish with available resources | Fail; do not report unsatisfiable |
| `EVIDENCE_MISSING` | Missing requested fact | Fail whole request |
| `EVIDENCE_AMBIGUOUS` | Unresolved source ambiguity | Fail whole request |
| `SOURCE_SCHEMA_CONFLICT` | Supported task answer excluded by original schema | Fail whole request; do not substitute another answer |
| `ANSWER_OUTSIDE_LIMITS` | Task-correct answer fits schema but not generation limits | Fail whole request; do not truncate or substitute |
| `MODEL_REFUSED` | Native refusal or valid refusal frame | Fail whole request |
| `MODEL_OUTPUT_INVALID` | Malformed frame or answer outside response/domain contract | Fail whole request; record decoder/backend settings |
| `MODEL_BUDGET_EXHAUSTED` | Reasoning/output hard cap reached without a complete accepted frame | Fail whole request; no partial success |
| `MODEL_BACKEND_TIMEOUT` | Model operation exceeded configured deadline | Fail whole request |
| `MODEL_BACKEND_UNAVAILABLE` | Backend/transport failed | Fail whole request |
| `RESPONSE_MISMATCH` | Stale/duplicate response or wrong request/state identity | Fail and diagnose protocol violation |
| `INVARIANT_VIOLATION` | A supposed certified transition has no valid continuation, or completed output fails the schema oracle | Fail; treat as implementation defect, never semantic unsatisfiability |
| `INTERNAL_ERROR` | Unexpected implementation failure | Fail and retain diagnostic trace |

These uppercase public codes map to §20's logical compiler outcomes; they do not
change its distinction between scope, construction failure and emptiness proofs.
All v1 errors are terminal and `retryable:false` within the generator. A client may
submit a new request after supplying facts, changing limits or restoring a backend;
that is not a hidden retry in the original measurement. Do not re-prompt the model
or ask the end user automatically as part of this v1 protocol.

Error precedence: explicit transport/refusal/budget outcome first; then complete
valid abort frame; then success framing/parsing/domain checks; then state/invariant
checks. A success frame delivered with a normal completion event may be accepted;
a transport-truncated candidate is not accepted by guessing it would have ended.
For a strict constrained run, an out-of-contract answer is also flagged as a decoder/
adapter defect; do not attribute it solely to the model's semantic reasoning.

### 23.5 Walkthroughs and implementation gates

[Serial request walkthroughs](serial_runtime_walkthroughs.md) provide complete
synthetic prompt/schema inputs, model-facing packets, illustrative final answers,
deterministic actions, assembled outputs and error variants. They are design traces,
not observed outputs from an implemented runtime. The machine-readable fixtures are
[serial_runtime_examples.json](serial_runtime_examples.json).

Before implementing broader experiments, test the serial state machine and codec:
normal EOS, multi-token indices, whole-list commit, failure before/after draft output,
escaped marker text inside JSON strings, malformed/truncated frames, grouped-slot
mapping, dependency-based scheduling, no partial output on late failure, and
compile-time contradiction detection. Evaluate model ability to report missing/
ambiguous/conflicting evidence separately from deterministic parser correctness.

## 24. Future directions — explicitly outside v1

### 24.1 Parallel holes within one request

Deferred at the user's request, 2026-11-24. Do not build a parallel hole scheduler,
concurrent model-session handling, distributed exclusion state or joint parallel
budget allocator for v1. Keep only the prerequisite information needed for the
serial plan; do not build a general parallel dependency-graph framework speculatively.

Future work must distinguish schema prerequisites, semantic/context dependencies
and shared resources. Missing schema edges do not prove semantic independence.
Two independently generated unique-list items can duplicate each other. Fixed
budget partitions can silently remove feasible documents. A future implementation
needs an exact joint feasibility/resource policy and defined model-context behavior,
not independent generation followed by collision retries. Dependency-pruned prompts
remain a separate semantic-quality experiment and are not a prerequisite for v1.

### 24.2 Alternative learned hole-filler

Deferred alongside parallelism. A future learned model could consume typed requests
and directly select option identities or generate values without the LLM prompt
interface. It would still need mechanisms for open-ended values, uncertainty/failure
reporting and the same validity/commit contract. An embedding or categorical scorer
alone does not cover arbitrary string/list filling.

V1 uses existing LLMs with the three adapter experiments. No alternative model,
classification-head training or architecture training is part of the current work.
Keep stable request meanings and output domains so replacement is possible later;
do not let hypothetical future model capabilities complicate the serial baseline.


### 24.3 Other JSON Schema versions and backward compatibility

Deferred by the user on 2026-11-26 to keep the MVP focused. Implement one semantic
contract: the selected subset of Draft 2020-12. Do not implement Draft 4/6/7/2019
translation, historical reference resolution, legacy tuple/numeric rules, or
unversioned dialect inference as MVP requirements. Preserve previously completed
compatibility code and archived evidence; do not expand them or use their coverage
as a reason to delay the MVP.

Reusing a demonstrably equivalent schema without compatibility machinery is
permitted in principle. Any future reintroduction must retain source provenance
and state that evaluation uses 2020-12 semantics; it must not silently claim
support for the source dialect. Systematic cross-draft equivalence checking is
also future work, not a new MVP project.

The present feature-screen working set is [2,179 candidates plus 29 construction
certificate cases](mvp_schema_working_set.md), from the 2,391 active corpus rows.
These are target-scope counts, not measured compiler acceptance.

## 25. Reusable breakpoint prompts and remaining failure modes

**Selected direction:** deterministic stems selected by compiled breakpoint type,
with variable fields bound at runtime. The exact initial catalog, examples and
three adapter renderings are in [hole_prompt_templates.md](hole_prompt_templates.md).
Descriptions augment the packet as data; they do not cause the compiler to invent
bespoke questions. `if` evaluation and forced structural emission do not themselves
require a model call. This section supersedes any earlier hand-written stems.

**Guarantee boundary:** AOT feasibility and completion-aware, budget-aware masks
must preserve a route to a complete success frame or an explicit failure frame.
Prefix validity alone does not establish this. Bind completion costs to the actual
tokenizer/backend, reserve closing syntax and end-of-answer costs, and account for
reasoning separately. A provider cap smaller than the certified budget is a
configuration/adapter error. A hard stop is never accepted as a completed value.

| Situation | Expected outcome |
|---|---|
| Schema requires 3 items but request limit permits 2 | `NO_INSTANCE_WITHIN_LIMITS` before calling the model |
| Schema permits 120-character strings, exact source answer has 80 characters, configured limit is 50 | `ANSWER_OUTSIDE_LIMITS`; no factual substitution/truncation |
| Source says EUR, schema allows only USD/GBP | `SOURCE_SCHEMA_CONFLICT` |
| Source omits requested price, despite numeric schema being satisfiable | `EVIDENCE_MISSING` |
| Model chooses USD although the source says GBP; both allowed | Schema-valid semantic error; not necessarily detectable by the runtime |
| Reasoning exhausts its cap before final answer, or transport times out | Budget/backend failure; no successful document |
| Correctly constrained final-answer stream becomes malformed or has no certified continuation | Implementation/adapter defect, not an ordinary semantic failure |
| Unrestricted experimental arm emits malformed JSON | `MODEL_OUTPUT_INVALID` |

The factual-answer versus limit distinction is generally discovered by the model
or trusted task-specific evidence checks, not schema satisfiability alone. A model
can fail to notice a mismatch or falsely report one; these are semantic evaluation
outcomes. If both original schema and limits exclude the answer, report the schema
conflict. Keep original constraints and deployment limits separately visible in
prompts. An explicit failure route prevents the interface from forcing the model
to choose a false answer, but does not guarantee it will use that route correctly.

These guarantees concern the proposed implementation, not proven properties of the
experimental prompt renderer. No production decoder or backend is implemented by
this documentation change.
