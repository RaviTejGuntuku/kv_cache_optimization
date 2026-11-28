# Nested choices separated by explicit JSON types

The compiler now allows a nested choice inside an outer `oneOf`/`anyOf` when
every outer branch asserts a distinct single JSON type. This implements the
existing support policy's independence rule; it does not permit arbitrary
intersections of choice systems.

The original D14 Data Package license definition is an example:

```json
{"oneOf":[
  {"type":"string"},
  {"type":"object",
   "properties":{"type":{"type":"string"},"url":{"type":"string"}},
   "anyOf":[{"required":["type"]},{"required":["url"]}]}
]}
```

`"MIT"`, `{"type":"MIT"}`, `{"url":"https://example.org/license"}` and
an object containing both fields are valid. `{}` and `{"type":3}` are invalid.
The inner `anyOf` does not threaten outer `oneOf` exclusivity: an object cannot
satisfy the string branch.

```mermaid
flowchart TD
  A[Choose string or object] --> B[Fill string]
  A --> C[Object branch]
  C --> D[Choose required-field alternative]
  D --> E[Generate fields within the object constraints]
```

## Compiler checks

The resolver recognizes explicit, distinct primitive types and gives each
selected branch an independent applicator context. `number` and `integer` are
considered overlapping. Missing types, overlapping types and multiple interacting
choice systems retain explicit rejection. The typed lowering pass independently
checks branch disjointness before admitting nested applicators. The existing
constructors still have to compile every supported branch; unsupported branches
are not silently discarded.

This initial resolver proof uses directly declared single types; it is not a
claim that every semantically equivalent type partition is recognized. General
union-type and reference-hidden partition proofs remain separate work.

There is no new runtime operation, SAT solver, cross-product enumeration or
retry mechanism. Existing union and object-presence plans execute the decisions.
The nested schemas remain a tree, with decisions reached only in the selected
branch.

## Evidence

`implementation/tests/test_type_separated_choices.py` uses D14's unchanged license
definition and original definitions container under a test `$ref` wrapper. This
is a fragment test, not a completed full-D14 run. It also checks both outer
applicators, overlapping inner alternatives, dead branches, and rejection of
number/integer overlap and joined choice systems against independent validators.

The complete D14 schema still requires the checked Draft-04 integer adapter.
Supplemental compilation remains 17/25. No new GPU result is claimed.
