# Numeric matching requirements

Numeric `contains`, `minContains`, and `maxContains` use the same ahead-of-time partition/count architecture as [regular predicates](regular_contains_partitions.md). Numeric leaves must be constructible as numeric DFAs; the general decimal path uses the declared significant-digit and exponent limits.

```json
{
  "type": "array",
  "items": {"type": "integer", "minimum": 0, "maximum": 3},
  "contains": {"minimum": 2},
  "minContains": 1, "maxContains": 1,
  "minItems": 2, "maxItems": 2
}
```

With the numeric profile supplied, `[0, 2]`, `[3, 1]`, and every other feasible order/value choice remain available. `[0, 1]` and `[2, 3]` are rejected. The compiler does not choose one witness or discard other feasible values.

## Construction and handoff

1. Compile the item domain and numeric predicate using the same numeric representation policy. Bounds, exact `multipleOf`, integer type predicates, and finite `enum`/`const` or supported finite exclusions are supported.
2. Compute the exact intersection and difference of the byte languages. Finite matching sets use exact decimal subtraction, including supported equivalent spellings. A predicate's string/boolean alternatives cannot match a numeric item.
3. Reuse the existing matching-count planner and reserved completion costs. The model chooses feasible counts, positions, and values. Each value prompt receives the selected positive or negative predicate.

A single required numeric field in the existing supported record constructor can be partitioned too; other fields retain their own value choices. Canonical-value construction intersects with the restricted numeric language, so converting to a uniqueness representation cannot restore removed values.

Given item and predicate DFAs with A and B states, partition construction has an O(A×B×alphabet-size) worst-case bound and is performed entirely at compile time. Numeric DFA construction has its own cost. Runtime uses existing DFA masks and count bookkeeping: no new decimal arithmetic, predicate validator, retries, or artifact protocol changes. Format remains `value-plan-v30`.

## Limits and verification

The declared numeric profile restricts representable values and spellings; this does not promise every JSON number spelling. Empty profile-restricted partitions yield `NO_INSTANCE_WITHIN_LIMITS` when they prevent completion, rather than claiming the unrestricted schema is unsatisfiable. Without a numeric profile, both leaves still need to lower to existing numeric DFA constructors; arbitrary unprofiled numeric domains are not added here.

Uniqueness combined with matching now uses the [canonical distinct matching constructor](unique_matching_construction.md). Mixed-type item unions, optional matching fields, and multi-field record predicates remain separate implementation gaps and are rejected explicitly.

Tests exhaust all wires in small numeric profiles against an independent exact-decimal validator, verify disjointness and preservation of the original domain, exercise all short integer array orders/counts, reject values from the wrong partition, and check required record fields. Results and the unchanged 26-case policy audit are in [the checkpoint](../experiments/results/pilot_20261126_numeric_contains/README.md). This is CPU correctness evidence, not a GPU or baseline-superiority result.
