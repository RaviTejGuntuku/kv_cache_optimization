# Tagged object alternatives

The compiler now accepts object `oneOf` alternatives when every pair can be
proved disjoint by a required field with nonoverlapping finite values. It also
accepts an object-typed parent's `required` rules alongside `anyOf`/`oneOf`.
These parent rules specialize each branch without merging property scopes.

```json
{
  "type": "object",
  "required": ["kind", "value"],
  "oneOf": [
    {
      "properties": {
        "kind": {"const": "point"},
        "value": {"enum": [0, 1]}
      },
      "additionalProperties": false
    },
    {
      "properties": {
        "kind": {"const": "line"},
        "value": {"enum": [[0, 1], [1, 0]]}
      },
      "additionalProperties": false
    }
  ]
}
```

`{"kind":"point","value":1}` and `{"kind":"line","value":[1,0]}`
are reachable. `{"kind":"point","value":[1,0]}` and `{"value":1}`
are invalid. The model selects a branch and fills its remaining holes; the
generator emits the fixed tag. All feasible alternatives are retained.

The proof requires the discriminating field in both branches. Different
optional tags are insufficient: the same object could omit both tags and match
both branches. Overlapping finite tag values are also insufficient. Numeric
equality is exact (`1` equals `1.0`), and Boolean `true` differs from numeric `1`.
Different primitive types continue to provide a separate disjointness proof.

Adding a required key does not declare it: a closed branch that does not declare
the parent's required key becomes infeasible. Parent `properties`, closure or
other assertion intersections still require their own exact normalization and
are not silently flattened. Same-instance applicator composition remains
rejected; alternatives inside distinct properties remain independent.

This is a polynomial structural proof over explicitly listed branches, required
fields and finite tag candidates. There is no SAT or branch search at runtime,
and no enumeration of combinations of independent property choices. Branch
construction and byte-budget feasibility use the existing compiler/runtime.

The GeoJSON supplemental case D15 motivates this shape, but the full original
Draft-04 schema still needs other compatibility/constructor work. These authored
feature tests are not extra benchmark tasks or a claim that D15 now passes.
Seventy-three small candidate checks agree with an independent validator, and
exhaustive generation of the example produces exactly its four valid values.
Sixteen focused tagged/applicator/presence tests pass, including optional tags,
overlap, exact equality, closure, type specialization and bounded completion.

The full Python regression suite passes **273 tests** in 79.265 seconds,
plus OCaml unit tests.
