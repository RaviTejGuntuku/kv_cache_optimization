# Bounded-recursion audit

Read-only audit, 2026-11-28. Compiler source reviewed through `57f5bdbb`; no compiler or runtime edits accompany this document. Source data: `experiments/results/20261128_schema_preserving_corpus/results.jsonl` and its exact case schemas.

## Finding

**Schema-preserving mode currently rejects feasible bounded recursive schemas. This is an error-propagation regression, not a necessary consequence of the recursion limit.**

All 23 `execution_profile_review` rows report `RESOURCE_PROFILE_UNAVAILABLE: Recursive-call allowance exhausted`. Eighteen were independently classified `construction_certificate_required`; five also have separate out-of-profile features. These counts do **not** mean that fixing recursion makes all 23 supported: later construction checks may still reject them.

The declared contract already permits bounded recursion. [Bounded static-reference generation](bounded_recursive_generation.md), lines 10–29, defines the limit as recursive-component entries **along one output path**; at zero remaining allowance, an optional child may be omitted and an array may be empty when the original schema permits it. [DESIGN.MD](../DESIGN.MD) requires preservation of feasible semantic alternatives **within the declared generation domain**. This is not unrestricted recursive-language generation.

## Why the regression occurs

1. [recursive_compile.ml](../implementation/compiler/recursive_compile.ml), lines96–102, decreases the remaining reference-entry allowance. Exhaustion raises `No_instance_within_limits`.
2. [diagnostic.ml](../implementation/compiler/diagnostic.ml), lines18–20, globally converts that code to `Resource_profile_unavailable` in schema-preserving mode.
3. The constructors that previously recognized an empty bounded child still catch only `No_instance_within_limits` or `Unsatisfiable_schema`: alternative collection (`lower.ml:77`), empty-array exits (`lower.ml:611`), optional object slots (`lower.ml:827`), and tuple prefixes/tails (`lower.ml:1770`). The converted exception escapes instead.
4. A recursive branch is explored during AOT construction even when the eventual output could stop earlier. Therefore increasing the allowance merely moves the same failure deeper; it does not repair the optional-child example.

The global conversion was useful for preventing silent pruning caused by representation/byte-budget failures. It also inadvertently turned a **proved empty subdomain under an explicit recursion profile** into a fatal operational failure.

## Separating examples

The following are minimal diagnostic schemas, not benchmark-authored tasks. Tested against the same compiler with `max_recursive_calls=2`, other profile defaults unchanged, and no numeric profile. The comparison uses the legacy integer-budget CLI with 100000 bytes only to isolate error propagation; legacy acceptance is not a general proof of schema-preserving completeness.

| Schema | Valid bounded examples | Schema mode | Legacy mode |
|---|---|---|---|
| `{"type":"object","properties":{"next":{"$ref":"#"}},"additionalProperties":false}` | `{}`, `{"next":{}}`, `{"next":{"next":{}}}` | Resource-profile error | Compiled |
| `{"type":"array","items":{"$ref":"#"}}` | `[]`, `[[]]`, `[[[]]]` | Resource-profile error | Compiled |
| `{"anyOf":[{"type":"null"},{"type":"object","properties":{"next":{"$ref":"#"}},"required":["next"],"additionalProperties":false}]}` | `null`, `{"next":null}` | Resource-profile error | Compiled |
| `{"type":"object","properties":{"next":{"$ref":"#"}},"required":["next"],"additionalProperties":false}` | No finite instance: every object requires another child | Resource-profile error | `NO_INSTANCE_WITHIN_LIMITS` |

The last case must still fail. Restoring bounded recursion must never manufacture a missing required child, substitute null, or weaken `minItems`. For the first schema, a chain with three recursive entries exceeds profile 2 but remains valid JSON Schema data; excluding it is the declared generation restriction. Excluding `{}` is the bug.

## Concrete benchmark evidence

These instances were checked against the **complete saved schemas**, using `jsonschema.Draft202012Validator`, not just the excerpts below. All six validations succeeded. Their schemas nevertheless failed in the original audit with allowance 128.

| Case / benchmark | Relevant recursive construct | Independently validated instances |
|---|---|---|
|1216 / SchemaBench-Complex-subset / `edamontology_edam-browser_ontology.schema.json`|`EDAMBrowserTerm.children` is an optional array whose items reference `EDAMBrowserTerm`; the root also requires metadata.|`{"id":"root","text":"Root","description":"Ontology root","meta":{"date":"2026-11-28","version":"1"}}`; the same object with `"children":[{"id":"term","text":"Term","description":"A term","children":[]}]`|
|1831 / SchemaBench-Escape-local / `520`|Root requires `name`, `description`, `options`; optional `subcommands` has `{"type":"array","items":{"$ref":"#"}}`.|`{"name":"tool","description":"A command","options":[]}`; the same object with `"subcommands":[]`|
|1583 / JSONSchemaBench-test / `Github_trivial/o47165`|Root references an expression `anyOf` with boolean/number/string bases plus recursive expression objects.|`false`; `{"expr":"x"}`|

These are counterexamples to treating the entire schema as unavailable merely because recursive expansion eventually reaches the allowance. The witnesses establish feasibility, not exhaustive coverage of their whole bounded languages.

## Recommended correction, not implemented here

Keep three outcomes distinct:

- **Empty within the declared generation domain:** no child completion exists at this remaining recursive allowance. Constructor-level reasoning may omit an optional field, choose an allowed empty array, or exclude that infeasible construction alternative.
- **Empty JSON Schema language:** actual unsatisfiability; do not infer this solely from exhausting a finite profile.
- **Operational or unproved construction failure:** overflow, unavailable proof, or resource failure. Propagate it; never swallow it as an absent optional field.

Use a dedicated typed empty-bounded-domain result/diagnostic rather than making every `RESOURCE_PROFILE_UNAVAILABLE` catchable. Preserve every alternative that remains feasible inside the profile. At the root, no surviving alternative should produce an explicit no-instance-within-profile result, distinct from global schema unsatisfiability.

This should operate on already-supported generation constructors. Do **not** blindly replace exhausted references with raw `false` schemas under arbitrary negation or `oneOf`: changing logical branch matching can change JSON Schema semantics. Existing disjointness and composition checks must remain intact.

Required regression checks before deployment:

- Exhaustive language equality for optional chains and bounded binary trees at allowances 0–3.
- Empty and nonempty recursive arrays, including a `minItems:1` case that has no terminal exit.
- Nullable/type-disjoint choices and mutual recursion with real base cases.
- Required-child cycles still fail; numerical/representation failures are still fatal rather than pruned.
- Re-audit the 23 cases as a new compiler cohort; do not overwrite the frozen audit or promise 23 newly accepted cases.

## All affected rows

`Certificate` means a structural candidate requiring a bounded-recursion construction certificate. `Outside` indicates an independent profile exclusion also needs to remain enforced.

| Case | Suite | Schema ID | Independent classification | Other exclusion |
|---:|---|---|---|---|
|1216|SchemaBench-Complex-subset|`edamontology_edam-browser_ontology.schema.json`|Certificate|—|
|1583|JSONSchemaBench-test|`Github_trivial/o47165`|Certificate|—|
|1819|SchemaBench-Complex-subset|`Mastriel_CuTAPI_cutmeta-schema.json`|Certificate|—|
|1831|SchemaBench-Escape-local|`520`|Certificate|—|
|1842|JSONSchemaBench-test|`Github_hard/o71528`|Certificate|—|
|1856|JSONSchemaBench-test|`Github_hard/o53084`|Certificate|—|
|1861|JSONSchemaBench-test|`Github_medium/o78957`|Certificate|—|
|2022|SchemaBench-Complex-subset|`dgiaretta_OAISIF_infopackage-v1.0.schema.json`|Certificate|—|
|2078|SchemaBench-Complex-subset|`germanbisurgi_jedi_meta-schema.json`|Outside|unique_item_domain:unrestricted_domain|
|2110|SchemaBench-Escape-local|`639`|Outside|presence_dependency_interaction|
|2166|SchemaBench-Complex-subset|`flag-schema.json`|Certificate|—|
|2178|JSONSchemaBench-test|`Github_hard/o36016`|Outside|oneof_outside_exact_local_constructions|
|2197|SchemaBench-Escape-local|`87`|Outside|oneof_outside_exact_local_constructions|
|2212|JSONSchemaBench-test|`Kubernetes/kb_221_Normalized`|Certificate|—|
|2213|JSONSchemaBench-test|`Kubernetes/kb_222_Normalized`|Certificate|—|
|2218|SchemaBench-Escape-local|`335`|Certificate|—|
|2244|SchemaBench-Escape-local|`400`|Outside|oneof_outside_exact_local_constructions|
|2294|JSONSchemaBench-test|`Kubernetes/kb_494_Normalized`|Certificate|—|
|2299|JSONSchemaBench-test|`Kubernetes/kb_496_Normalized`|Certificate|—|
|2345|JSONSchemaBench-test|`Kubernetes/kb_196_Normalized`|Certificate|—|
|2361|SchemaBench-Escape-local|`459`|Certificate|—|
|2384|JSONSchemaBench-test|`Kubernetes/kb_1161_Normalized`|Certificate|—|
|2385|JSONSchemaBench-test|`JsonSchemaStore/cloudformation`|Certificate|—|
