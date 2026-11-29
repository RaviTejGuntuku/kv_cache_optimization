# Checked Draft-07 compatibility

The primary target remains JSON Schema Draft 2020-12. Original benchmark T04
(`partial-repo-review`) declares Draft-07, so the compiler accepts an explicitly
checked shared subset without changing the benchmark input or its validator.
The artifact retains the original `source_schema`.

Pipeline: structural checks → local static reference resolution → dialect
compatibility pass → typed schema AST → normalization → typed plan lowering.
The compatibility pass runs after resolution so JSON Pointer targets stored in
extension containers cannot bypass dialect checks. It traverses schema positions;
instance-valued annotations, defaults, constants and enum values remain opaque.

Supported shared rules include homogeneous arrays, object properties and closed
pattern dictionaries, primitive constraints, and the existing supported Boolean
and conditional combinations. Compiler restrictions still apply. T04's array
versus dictionary `oneOf` is type-disjoint, and its key pattern is regular.
`$defs` is not a Draft-07 keyword, but local JSON Pointers can address schemas
stored there; the compiler does not treat the container itself as an assertion.

This pass explicitly rejects legacy tuple `items`, `additionalItems`,
`dependencies`, asserted format profiles, mixed dialects, and newer assertion keywords
such as `prefixItems`, `dependentRequired`, `minContains` and unevaluated
constraints. It does not reinterpret newer keywords under a legacy declaration.
Reference objects with assertion siblings remain rejected by the resolver:
Draft-07 ignores those siblings, whereas Draft 2020-12 applies them. Recursive
references, nested resources and external references retain existing limitations.
Draft-04 and Draft-06 are not enabled by this pass.

Sources: [Draft-07 reference semantics](https://json-schema.org/draft-07/draft-handrews-json-schema-01#rfc.section.8.3)
and [Draft-07 array and dependency assertions](https://json-schema.org/draft-07/draft-handrews-json-schema-validation-01).

Validation includes the unchanged T04 reference and invalid key probe using an
independent Draft-07 validator, opaque annotation payloads, homogeneous arrays,
explicit rejection of changed semantics, and a JSON Pointer into an extension
container. These are constructor checks, not learned-model success evidence.

Checkpoint: all 212 local Python regressions pass after updating the obsolete
blanket Draft-07 rejection expectation; 12 focused Linux tests pass. Original
T04 completes with schema-valid GPU output under both conformance-only and
source-grounded policies, but neither sample fills a nonempty pattern dictionary.
See [raw results and limitations](../experiments/results/pilot_20261126_draft7/README.md).

Format annotations now follow the explicit [default annotation policy](format_annotation_policy.md).
