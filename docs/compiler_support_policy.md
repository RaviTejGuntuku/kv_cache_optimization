# Selected initial compiler support policy

**2026-11-27 superseding decision:** interpret benchmark imports using Draft
2020-12 semantics regardless of their original dialect declaration. Preserve
the original schema and declaration as provenance, and supply the same effective
2020-12 schema to our compiler, baselines, and validation oracle. This is explicit
reinterpretation, not backward compatibility or a claim of source-dialect conformance.
Do not translate legacy assertions. Invalid 2020-12 keyword shapes remain invalid;
reference failures and implementation restrictions remain separate failures.
Re-score saved examples under the effective semantics rather than assuming old
labels. See [the import decision and headroom audit](draft202012_reinterpretation.md).

The November 26 dialect archive and its 2,179-case working-set count are historical,
not the denominator under this new policy. Completed experiment manifests stay
immutable. Legacy compatibility adapters remain future work.

2026-11-24. **Accepted baseline.** Checked against the cached corpus. The authoritative implementation requirements are in [design §20](json_generation_design.md#20-authoritative-baseline-selected-implementation-decisions); the model–generator discussion is reopened in §21. This describes the intended implementation contract, not currently implemented generator coverage. It preserves the selected macro architecture and makes the collection boundary more precise.

## Governing rule

**Support constraints that lower into independent value domains, local structural choices, counters, or bounded recursive procedures. Reject combinations requiring a general joint constraint search in the initial compiler.**

Compilation must retain every feasible semantic alternative within declared generation limits. Unsupported analysis, an unsatisfiable schema, and an insufficient generation budget are different outcomes. A deadline never proves unsatisfiability. Runtime may update counters and exclusion data structures; it must not run a general SAT/SMT solver or repair an invalid document on the primary path.

## Feature decisions

| Feature | Initial target | Explicit boundary |
|---|---|---|
| `type`, `const`, `enum` | Support, including object/array enum values | Filter finite candidates against all sibling assertions; JSON equality, not serialized-text equality |
| Numeric bounds and `multipleOf` | Support | Exact decimal/rational arithmetic; explicit numeric output limits; completion-aware value generation |
| String lengths and `pattern` | Support regular-language syntax | DFA-based handling; no fixed state cap. Initially exclude backreferences and lookaround syntax; word boundaries/internal anchors are adapter work, not excluded features |
| Named keys, `required`, `additionalProperties`, property counts | Support | Required undeclared keys use the applicable additional-property rule. Counts include generated extra keys |
| `patternProperties`, `propertyNames` | Support disjoint key languages and key filtering | Reject pattern/pattern and declared-key/pattern overlap as previously selected; never implement priority between matching rules |
| `allOf` | Support deterministic merging and independent subplans | Intersect local value constraints exactly. Preserve each conjunct's own additional-property scope. Reject interacting choice composition |
| `anyOf` | Support branch selection and independently nested choices | A selected branch suffices; do not require other branches to fail. Retain all feasible branches |
| `oneOf` | Support disjoint type/tag branches and exact local finite-domain/presence constructions | Type/tag partitions, finite value sets and exact-one field presence only; no general subtraction of overlapping object branches |
| `if` / `then` / `else` | Finite scalar controller with isolated consequences | Include absence if controller optional; preserve actual guard truth on absence. Reject controller rewrites and cross-controller chains |
| `dependentRequired` / `dependentSchemas` | Presence-implication graphs isolated from other choice systems; schema form reducible to those rules | Defer combinations with other choices, exclusions or property-count bounds unless an exact local construction is established |
| `not` | Finite value exclusions and a forbidden field | Defer arbitrary object/array negation and composition with overlapping choices |
| `items`, `prefixItems`, min/max item counts | Support bounded homogeneous arrays and ordinary positional tuples | Heterogeneous tuples combined with uniqueness/matching constraints are deferred |
| `uniqueItems` | Scalars; finite enums; closed acyclic records with independent fields | Detailed record boundary below. Defer arbitrary object/array domains |
| `contains`, `minContains`, `maxContains` | One matching predicate per array that admits exact matching/nonmatching domains | Scalar predicates or a local scalar-field test on an otherwise supported item. Defer several interacting matching predicates |
| Static `$ref`, `$defs`, `$id`, `$anchor` | Support versioned static resolution | No network fetching during generation; missing dependencies are packaging errors, not feature exclusions |
| Static recursive `$ref` | Support productive recursion with declared depth/size limits | AOT bounded productivity; no recursive unique-item domain; reject unhandled zero-progress reference cycles |
| `$dynamicRef` | Reject | Do not silently reinterpret as static resolution |
| `unevaluatedProperties` / `unevaluatedItems` | Exact static reductions only | Defer branch-dependent annotation tracking; never replace them blindly with `additionalProperties`/`items` |
| `format` | Annotation mode by default; explicit assertion adapters when required | Never advertise full Format-Assertion vocabulary support from a partial list. Reject an asserted format without an exact constructor/checker |
| `contentEncoding`, `contentMediaType`, `contentSchema`; descriptive annotations | Preserve as annotations under the standard vocabulary | They do not become extra generation assertions. External application contracts must be explicit |
| Dialects and extensions | Interpret all benchmark imports as Draft 2020-12 | Retain original declarations as provenance; no legacy adapters. Reject invalid 2020-12 syntax. Unknown required vocabularies remain unsupported; unknown annotations are not invented constraints |

The normative keyword meanings come from [Draft 2020-12 Core](https://json-schema.org/draft/2020-12/json-schema-core) and [Validation](https://json-schema.org/draft/2020-12/json-schema-validation). The eligibility restrictions above are our implementation policy, not restrictions asserted by the standard.

## Important combinations

| Combination | Decision and reason |
|---|---|
| Integer bounds + `uniqueItems` + array length | Support: bound/count the available integer domain; exclude emitted values |
| String DFA + length + `uniqueItems` | Support: count bounded accepted strings and exclude exact previously emitted strings |
| Closed record + optional/nested independent fields + `uniqueItems` | Support the product construction below |
| Record containing an array + `uniqueItems` | Defer initially, even if every field eventually contains primitives |
| One supported `contains` + `uniqueItems` | Support when both matching and nonmatching domains have exact distinct-value capacities; otherwise reject this combination |
| `contains` + `maxContains` | Support exact matching counts; additional matches cannot be left to chance |
| `oneOf` string vs object; object then chooses required fields | Support: type determines the outer branch, so the inner object choice cannot make the string branch match |
| Outer `anyOf`; nested choice in a property or item | Support when no separate conjunct couples them: unselected outer branches impose no exclusion requirement |
| Outer overlapping `oneOf`; nested choice can change which outer branches match | Defer: this needs branch-exclusion reasoning |
| Two conditionals on independent controllers and disjoint targets | Support; a shared JSON object alone is not interaction |
| Conditional writes another conditional's controller | Reject initial fragment |
| Pattern overlap, even when value assertions happen to agree | Reject under the selected conservative policy; do not weaken it by dropping keys |
| Recursive child + ordinary array length limits | Support bounded procedures and reserved completion capacity |
| Recursive child + whole-item uniqueness | Defer unless the item domain is a finite explicit enum |

## Precise remaining boundaries

- **Safe normalization:** flatten conjunction-only `allOf` and union-only `anyOf`, or retain shared equivalent plans. Do not flatten nested `oneOf`. Intersecting one choice with deterministic local assertions is linear branch filtering and is allowed; joining several choice systems is not. Ordinary base assertions are intersected exactly before offering choices; they are never overwritten by a branch.
- **Independence test:** accept disjoint property/item subplans, parent alternatives separated by an enforced type/tag, and descendant choices within a selected `anyOf` branch. A different source path alone is insufficient. If the supported tests cannot establish independence, initial compilation reports unsupported composition; it does not invoke a general solver.
- **Presence dependencies:** cycles and chains of `dependentRequired` alone are allowed. Compute strongly connected groups and implication closure AOT; selecting a field activates its closure. The subsystem must not also contain exclusions, conditional/controller rewrites, interacting unions, or min/max property counts. Empty forced value domains disable the corresponding trigger. This is different from unrestricted conditionals.
- **Static closure:** lower `unevaluatedProperties: false` only when evaluated keys are statically known and exact local scopes are retained. Lower `unevaluatedItems: false` only for deterministic prefix/item evaluation where an equivalent positional plan is proved. Otherwise reject the combination. The current corpus screen is conservative for the latter reduction.
- **Formats:** default to the standard annotation vocabulary. For explicitly asserted formats, prioritize exact adapters for `date`, `time`, `date-time`, `duration`, `uuid`, `ipv4`, `ipv6`, `hostname`, `email`, `uri`, and `uri-reference`. Defer assertions for IDN/IRI, regex-as-data, URI templates, and custom formats initially. Implement full specified syntax for each supported adapter, including calendar/time validity where relevant; a convenient example template is insufficient. Reject required Format-Assertion vocabulary declarations until every mandated format is implemented. Do not silently treat an asserted but unsupported format as annotation.
- **References/dialects:** bundle and hash static dependencies before compilation. Benchmark imports explicitly select Draft 2020-12 at schema locations, including embedded resources, regardless of source declarations. Apply this policy to bundled dependencies too. Never guess Draft 7 from tuple syntax or run a legacy adapter on an effective benchmark schema. Keep original and effective hashes distinct. The earlier portable-common profile is historical compatibility work, not an active obligation.

These are engineering restrictions. For example, lookaround may still describe a regular language; its initial exclusion is an adapter/scope choice, not an undecidability claim. The format adapter list is a partial application profile, not a claim of full Format-Assertion conformance.

## The narrow object-uniqueness construction

A supported record is a closed object with independently constrained fields. Each field is a scalar domain, finite explicit enum, or another supported closed record. A field may be optional. No variable-length arrays, recursion, dependencies, conditionals, pattern keys or cross-field constraints occur inside this construction.

Treat optional absence as a distinct value, not `null`. An optional nested record has alternatives “absent” or its complete record domain. Count products and sums symbolically; do not enumerate all records. Use JSON-value equality: field order does not distinguish objects, and `1` and `1.0` are the same number. A canonical encoding is an internal equality representation, not a new schema constraint.

At runtime exclude the **entire previously emitted record**, not every reused field value. For example, `{ "code":"A", "mass":10 }` and `{ "code":"A", "mass":20 }` are distinct and must both remain possible. A trie of used canonical records plus remaining-domain metadata can guide hole generation without retries.

This is a modest extension of the earlier required-fields-only proposal. It is not general object uniqueness. The audit classifies syntax; the constructor and cost-aware completion certificates still need implementation.

## Why a hashset is necessary but insufficient

Let a homogeneous array draw from a finite, generation-bounded domain D. Without matching requirements, n unique items require `n <= |D|`. With one matching predicate P, let `M = D ∩ P`, `U = D minus P`. For n items and k matches, require:

- `minContains <= k <= maxContains` (using the keyword defaults).
- `k <= |M|` and `n-k <= |U|` when unique items are required.
- Matching/nonmatching domains must be nonempty whenever their allocated count is positive.

The model may choose any feasible n, k, ordering, and values. Do not force matching items to come first. For a remaining slot, offer match/nonmatch only if the remaining count/capacity can still be satisfied. Membership and distinctness are then incremental operations.

**Capacity is not a complete output-budget proof.** Different strings/records cost different bytes or tokens. AOT metadata must also describe feasible remaining output costs; selecting an expensive value must leave room for the rest. Use exact cost-aware tables/constructors within configured limits, not merely the cheapest single witness. Runtime exclusion updates are expected; general feasibility search is not.

## Concrete corpus evidence

[Unchanged schema excerpts and validated instances](compiler_support_examples.json) include source IDs, source hashes, JSON Pointers and validators. These decisions concern the named feature excerpt; another feature may still block the full source schema.

| Corpus example | Decision | Separating instances |
|---|---|---|
| mdonigian `eval-032`, `telemetry_tags` | Support unique integer IDs | `[1,2,7]` valid; `[1,1]` and `[0]` invalid |
| mdonigian `eval-401`, `composition` | Support optional independent record fields | Same component code with masses 10 and 20 is valid; two identical complete records are invalid |
| mdonigian `eval-478`, `cut_units` | Support nested closed records | A record without `slopes` differs from the same record with `slopes`; exact duplicates fail |
| mdonigian `eval-476`, `hives` | Defer whole-record uniqueness | Its `treatment_history` field contains a variable-length array. Do not prohibit that optional field merely to make generation easier |
| Complex `watchdogpolska_fajne-dane_campaign_template-schema.json`, `core_fields` | Support matching object names | An item with name `institution_id` satisfies `contains`; a list containing only name `other` fails |
| JSONSchemaBench `Github_hard/o84205`, `license` | Support nested independent choices | `"MIT"`, `{ "url":"https://example.org/license" }`, and an object with both `type` and `url` satisfy it; `{}` fails |

The collection scan covers all **300 cached schemas containing `uniqueItems`**. **158** fit the proposed item-domain construction at every explicit uniqueness site; **142** do not (including missing/legacy source cases). This is collection-only eligibility, not whole-schema conformance coverage.

Among the earlier unresolved rows, **10 of 43** unclassified uniqueness cases and **7 of 10** restricted-object cases fit this rule. In mdonigian, the four integer-list cases plus `eval-398`, `eval-401`, and `eval-478` fit; `eval-476` does not. Other exclusions and format requirements remain independent.

The example artifact also includes the complete GeoJSON `Github_medium/o19022` schema and progress-record `Github_trivial/o64859` schema, with valid/invalid instances. These verify inherited-tag separation and a choice combined with ordinary common fields.

## Cost expectations and implementation gates

| Construction | AOT work | Runtime work |
|---|---|---|
| Scalar bounds / finite enum | Exact intersections and finite candidate filtering | Local domain selection; arbitrary-precision costs depend on digit length |
| Regular strings / keys | DFA construction and intersections; potentially exponential state growth in regex size | Transitions and bounded completion metadata; token-mask cost still must be measured |
| Independent closed products | Structural sums/products of counts, plus output-cost metadata | Field traversal and exclusion-trie updates; not enumeration of all records |
| One matching predicate | Build both domains; count feasibility tables | Counters, domain selection, distinctness updates |
| Independent local choices | Build each complete local alternative; retain shared subplans | Choose a certified alternative, then execute it |
| Productive recursion | Dynamic programming over schema procedures and configured budgets | Calls to reached procedures, budget updates and certified choices |

Polynomial work in an explicit budget is not necessarily polynomial in the number of bits used to write that budget. No blanket “all compilation is polynomial” claim is warranted: DFA construction and multi-constraint products can still be expensive. The goal is to keep such work out of the serving loop and measure artifact growth.

A production compiler must distinguish `unsupported_feature`, `missing_dependency`, `invalid_schema`, `no_instance_within_limits`, and `compiled`. The current audits only establish feature eligibility. A clear support policy does not substitute for implementing and testing those compiler gates.

## Combined corpus accounting

See [the combined-policy report](compiler_support_coverage.md) for whole-schema
screening, separate source/dialect issues, remaining construction certificates,
and the exact limits of these counts. They are not implemented acceptance rates.
