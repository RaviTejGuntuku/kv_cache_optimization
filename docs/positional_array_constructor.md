# Positional array generation (artifact v25)

The general constructor supports an explicit array type with `prefixItems`, a
homogeneous `items` tail, and `minItems`/`maxItems`. Prefix positions are optional
unless the length minimum requires them. `items: false` closes only the tail.
This is generation from item domains, not selection from a whole-array enum.

For example:

```json
{
  "type": "array",
  "prefixItems": [{"enum": ["a", "long"]}, {"const": "tail"}],
  "items": false,
  "minItems": 2
}
```

At a 12-byte document limit, only `["a","tail"]` fits. At 15 bytes,
`["long","tail"]` also remains available. The model sees the feasible first-item
choices; the generator reserves the complete second item before allowing one.

## Compiler and runtime contract

The OCaml `Tuple` plan stores compiled prefix plans, an optional tail plan, and
bounded length limits. Compilation visits reachable positions, computes minimum
completion costs, and caps the length at a false/uninhabited position or the
declared byte limit. A false tail caps length at the prefix size. Impossible
minimum lengths and insufficient representation budgets retain distinct errors.

At runtime, monotone minimum-cost calculations determine the feasible length
range under the current enclosing budget. The model selects a length, then fills
positions sequentially. Every item is given the budget left after reserving the
remaining items, commas and closing bracket. The prompt adapter uses the relevant
prefix subschema for each position and the `items` schema only after the prefix.
No SAT search, retries, or repair is introduced.

Runtime length selection uses binary search with prefix-cost evaluation; item
execution maintains a running suffix minimum. Costs are polynomial in the prefix
size and logarithmic in the bounded length range, followed by output-size work.
The existing replay-based diagnostic runtime remains a separate performance
limitation; this does not claim persistent serving execution.

## Current boundary and evidence

Non-enumerated tuples combined with `uniqueItems: true` or `contains` remain
outside the selected initial collection boundary. `uniqueItems: false` and
`minContains`/`maxContains` without `contains` have no effect. Other assertion
intersections that cannot yet be normalized remain explicit gaps.

Four focused tests include 360 independent candidate/budget comparisons,
shorter prefixes, forbidden positions/tails, unconstrained tail values, exact
suffix reservation, malformed artifacts, and prompt selection. An HTTP workbench
round trip selected the second label and emitted `["long","tail"]` at exactly
15 bytes. The frozen `38cec031` GPU snapshot does not include this later change.

All **257 Python regressions** pass (183.200 seconds), plus the OCaml unit tests.

The following normalization increment also supports nullable tuples and other
type unions: array-specific assertions are removed only after a branch's type is
known to be non-array. Structural schema validation still runs first. Thus a
permitted `null` survives even if every tuple exceeds the byte budget, and
contradictory item-count bounds do not invalidate Boolean/null values. Eighteen
nullable value/budget probes and five non-array probes agree with an independent
validator. The focused tuple/AST/finite-literal run passes 23 tests.

After this normalization, all **259 Python regressions** pass (185.513 seconds),
plus the OCaml unit tests.
