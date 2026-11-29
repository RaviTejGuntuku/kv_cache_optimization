# Type-specific assertions without an explicit type

A JSON Schema keyword does not implicitly assert its applicable instance type.
For example, `{"required":["x"]}` accepts `null`, strings, numbers, booleans and
arrays. Only objects must contain `x`. Conversely, `{"minLength":3,"maxLength":1}`
excludes strings but still admits the other JSON types.

The compiler now lowers schemas with supported type-specific assertions and no
explicit type to six disjoint alternatives: null, boolean, number, string, array,
and object. Integer is included in number. Each branch retains only the
assertions applicable to that type. The same specialization is used for explicit
type unions. Array and numeric specialization already existed; this change adds
string and object specialization and selection of all six types when absent.

This does not relax unsupported constructors. If an applicable branch cannot be
compiled, compilation still fails explicitly rather than discarding that type.
A proven empty branch may be removed. Representation and byte limits remain
part of the existing generation contract. Conditional and Boolean applicator
semantics are not erased by this specialization.

The number of immediate type alternatives is at most six. Runtime uses the
existing union plan and native value generators; no runtime validation/retry loop
or solver is introduced. The model can choose among all supported feasible types.

## Validation and remaining gap

`implementation/tests/test_type_specific_assertions.py` checks independent
Draft202012Validator agreement for missing type, mixed type-specific assertions,
explicit unions, dependencies, positional arrays, and contradictory local bounds.
Candidates include every JSON type and both valid and invalid objects/arrays.

This resolves the earlier failure inside the `properties` field of unchanged
supplemental **D19 (STAC)**. D19 now reaches its separate nonfinite `contains`
constructor gap at `/properties/stac_extensions`, recorded in
`experiments/results/pilot_20261126_type_scopes/stac-compile.json`.
At that checkpoint D19 was still rejected and supplemental coverage was 16/25.
The subsequent [v26 matching-array constructor](nonfinite_matching_arrays.md)
now accepts it. Neither checkpoint claims a new GPU result.
