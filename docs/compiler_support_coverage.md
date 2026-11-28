# Initial compiler scope: resolution and corpus impact

**Historical mixed-dialect report.** The user narrowed active scope to Draft
2020-12 on 2026-11-26. Use the [new scope audit](draft202012_scope_audit.md) and
[active profile](draft202012_support_profile.json) for current denominators.
The older counts below are preserved for provenance.

2026-11-24. The [support policy](compiler_support_policy.md) is the recommended initial implementation scope. It resolves the feature decisions; these audits do not implement the generator or prove acceptance of every input schema.

## Recommendation

Build the compiler around independent constrained-value domains, exact local choices, collection counters and bounded recursive procedures. Preserve feasible alternatives. Reject unsupported interactions explicitly. Do not add a general SAT/SMT solver to the initial serving path or enumerate whole-document alternatives.

Keep static recursion, scalar uniqueness, independently structured closed-record uniqueness, and one matching-item predicate per array. Keep the bans on dynamic references, overlapping key patterns, unrestricted conditional chains, general object/array uniqueness, and interacting choice systems outside the stated local constructions. The policy lists precise exceptions and combinations.

## What the counts actually establish

| Cached suite | Feature candidate | Outside profile | Construction check | Missing reference | Invalid schema | Dialect pin/adapter |
|---|---:|---:|---:|---:|---:|---:|
| Benchson | 132 | 11 | 4 | 3 | 0 | 0 |
| mdonigian | 432 | 66 | 0 | 0 | 2 | 0 |
| ExtractBench | 5 | 0 | 0 | 0 | 0 | 0 |
| JSONSchemaBench | 2571 | 199 | 84 | 0 | 1 | 0 |
| SchemaBench Complex (cached) | 594 | 181 | 36 | 18 | 0 | 59 |
| SchemaBench Escape (model schemas) | 558 | 187 | 17 | 12 | 0 | 51 |
| **Total** | **4292** | **644** | **141** | **33** | **3** | **110** |

These 5,223 entries are **cached schema rows**, identified by benchmark, ID and content hash. Seven IDs repeat with different contents. Complex includes 888/936 schemas; Escape includes 825 `model_schema` entries, not the separate verification contracts; Custom is absent. Do not label this complete benchmark coverage.

- **Feature candidate:** passes this combined structural screen. Still needs correct dialect import, feasibility, generation-limit checks and implemented constructors. Not a successful-generation count.
- **Outside profile:** fails a stated conservative construction rule. This is not a claim that the schema is impossible or inherently expensive.
- **Construction check:** targets supported functionality, with one specific remaining implementation certificate below. No additional user design choice is required.
- **Missing reference:** dependency packaging/invalid-pointer problem; not a ban on static references.
- **Invalid schema:** fails structural metaschema validation under its declared/default dialect. Regex-format validation was disabled here to avoid conflating Python regex syntax with ECMA syntax.
- **Dialect pin/adapter:** uses an unversioned or unrecognized dialect URI. Versioned official HTTP/HTTPS aliases are explicitly mapped by the loader. Custom and unversioned meanings are not guessed.

Priority is schema/dialect validity, then feature exclusion, then missing dependencies, then construction certificates. Row artifacts retain overlapping reasons. Format-assertion eligibility is **not included** in this table; it depends on the explicitly selected assertion profile and evaluator environment.

The earlier 4,371-candidate figure did not include these source/dialect gates, the refined collection policy, or the latest independence rules. Comparing the totals as if they were measured compiler regressions would be incorrect.

## Resolution of the old unresolved groups

| Old group | Resolution |
|---|---|
| Recursion | Keep productive static recursion. After other gates, **117** rows specifically need bounded recursive-procedure analysis. Compile reusable procedures; prove safe exits under limits AOT; instantiate only reached layers. Do not claim all 117 already satisfy the body restrictions. |
| Choice interactions | Safe union/conjunction normalization, inherited required tags, local deterministic branch filtering and full reference-context visits remove **55 of the earlier 73 flags**. The remaining **18** are outside the current independence proof rules, not proven hard instances; other gates can also exclude them. |
| Uniqueness | Scalars, finite enums and closed independent acyclic records are in. Optional fields and nested closed records are permitted; array-valued/coupled/recursive record domains are deferred. Whole-record equality is preserved. |
| Matching requirements | The outstanding object-name predicate fits one matching/nonmatching partition. It is in scope. Multiple interacting predicates and heterogeneous tuple interactions remain out. |
| Regex | Regular syntax remains in scope without a fixed state cutoff. After other gates, **24** rows still require a verified adapter/completed automaton. These are implementation checks, not a new regex size exclusion. |
| References | Static resolution is supported. The final **33** dependency-error rows need bundled targets or corrected pointers, not a new generator capability. |

The **141 construction-check rows** are exactly **117 recursive + 24 regex** cases after the other gates. None remain under a generic item-shape, unknown-choice, or shared-reference-context label. This does not manufacture proofs for the compiler: those two concrete components must still be built and measured before accepting their schemas.

## Useful cases we retain

[Eight unchanged corpus examples](compiler_support_examples.json), checked against **23 satisfying/violating instances**, include:

| Example | Why it belongs |
|---|---|
| mdonigian `eval-032`: positive integer telemetry tags | Domain capacity plus exact exclusion supports unique numeric lists. |
| mdonigian `eval-401`: mineral composition records | Independent optional fields fit a symbolic product; repeated component codes with different masses remain legal. |
| mdonigian `eval-478`: cutting-unit records with optional slopes | Optional nested records are still independent products. Absence is distinct from an object or null. |
| Watchdog campaign `core_fields` | One `contains` rule tests whether `name` belongs to a two-string enum. Matching/nonmatching domains are straightforward. |
| JSONSchemaBench `Github_hard/o84205`: license | String-vs-object selects a type; inside the object, type/url presence is a separate choice. |
| JSONSchemaBench `Github_medium/o19022`: GeoJSON geometry | The inherited required `type` tag separates geometry alternatives. Coordinate constraints stay local to each alternative. |
| JSONSchemaBench `Github_trivial/o64859`: progress record | An `allOf` adds ordinary common fields to a state choice. Filtering one choice by local assertions does not create a product of choices. |

**Concrete sacrifice:** mdonigian `eval-476` requires unique hive records and allows an array-valued treatment history inside each record. The initial whole-record uniqueness construction does not cover that domain. Omitting the optional treatment history to sidestep the problem would violate alternative preservation.

**Conservative choice sacrifices:** the remaining 18 include `JsonSchemaStore/codeship-services`, `JsonSchemaStore/venvironment-basic-schema`, and `Github_hard/o43189`. Some may admit useful further simplifications; rejection here means the current local proof rules do not certify the complete interaction. It is not an assertion that each contains a hard SAT instance. Their complete pointer/interaction evidence is retained in `resolved_scope_reviews.json`.

## Source and evaluation decisions

- Import Draft 4/6/7 and the static supported portion of 2019-09 through verified adapters. Defer Draft 3 initially: 55 cached sources declare it, although some already fail other scope gates. Native generation semantics remain Draft 2020-12.
- mdonigian `eval-346` and `eval-353` use array-valued `items` without an older `$schema`. Under our explicit default 2020-12, they are invalid. A separately reported Draft-7 import or equivalent `prefixItems` rewrite can recover their intended tuple feature; do not silently reinterpret the original.
- JSONSchemaBench `Github_ultra/o15286` repeats an enum member under Draft 4's metaschema. This is a source-validity issue, not an inability to choose enum values.
- Unversioned dialect URIs need an explicit manifest pin. Do not infer historical semantics from what a mutable URL happens to return today. Unknown custom vocabularies require verified semantics.
- Default `format` behavior is annotation. The policy explicitly names the initial assertion-adapter targets. Record every installed format checker in the evaluation manifest: JSONSchemaBench's `FormatChecker` does not imply that every named standard format is checked.
- The reproduced JSONSchemaBench IP/UUID callback bug is separate. Report upstream and corrected-oracle results distinctly. Our reproduction environment did not install a `date-time` checker; do not infer format coverage merely from the constructor call.

## Cost and implementation commitments

AOT: exact local intersections, regex compilation, value/record capacity, matching quotas, recursive productivity, and cost-aware completion metadata. Runtime: semantic choice, deterministic serialization, local masking, counters and exclusion-trie/hashset updates. No general solver in the serving loop.

Capacity checks alone do not establish a byte/token budget guarantee. Reserve a complete continuation after every offered choice, including variable-length values and mandatory descendants. No partial automaton, arbitrary 64-option truncation, forced witness, or silent repair substitutes for that contract. The separate bounded-retry experiment remains optional and must report retries honestly.

These are design decisions with constructive approaches, not measured full-compiler timing claims. AOT can still be costly, especially regex determinization and budget-indexed products. Measure those costs before choosing implementation resource limits; resource exhaustion is distinct from unsatisfiability.

## Evidence

- [Per-schema combined dispositions](final_support_profile.json).
- [Structural dialect check](schema_dialect_audit.json).
- [Collection construction eligibility](collection_support_resolution.json).
- [Reference/choice refinements](resolved_scope_reviews.json).
- [Regex construction reruns](regex_adapter_review.json).
- [Pinned format-oracle reproduction](benchmark_format_oracle_check.json).

All source rows are content-hash keyed. These artifacts support the stated recommendation and feature-screen counts. They do not establish end-to-end semantic quality, serving performance, or final schema-conformance rates; those are implementation/evaluation deliverables, not unresolved feature-policy decisions.
