# Unique items with matching requirements

## Implementation status

The AOT cost planner in `Distinct_costs` now feeds a typed `Distinct_matching` plan and the native `distinct_matching_array` operation. Combined `uniqueItems` + `contains` is enabled when the existing matching constructor can split the item domain into two disjoint canonical value languages. This includes supported string/numeric predicates and required fields in eligible canonical records. Compiler and runtime must both use **value-plan-v31**. The ordinary uniqueness constructor also uses the shared cost planner.

Each partition carries an independently valid distinct-array subplan with its canonical item domain, capacity histogram, and prefix costs. The combined runtime interleaves values from these subplans into one array; it does not emit nested arrays. This reuses the existing domain validation and canonicalization contract.

## Exact costs without enumerating values

Start with two disjoint canonical value DFAs: matching and nonmatching. Each DFA must represent one wire per semantic value. Existing capacity analysis supplies a histogram of distinct values by wire length, capped sufficiently for the declared item limit.

`Distinct_costs.compile` constructs:

- `matching_prefix[k]`: bytes for the cheapest k distinct matching values;
- `other_prefix[k]`: bytes for the cheapest k distinct nonmatching values;
- `cost_by_count[n]`: minimum complete-array bytes for n items, respecting matching bounds, or `None` when no completion fits the limits.

For a particular matching count k, the cost is:

`2 + max(0, n−1) + matching_prefix[k] + other_prefix[n−k]`.

To compute the minimum for every n, reserve the minimum required matching values, then merge the two nondecreasing sequences of marginal costs, respecting the maximum matching count. This is exact: any cheapest selection with a fixed k uses the cheapest k values from its partition. The merge computes only minimum costs; it does not select a semantic assignment, value, or item order for the model.

Time and space are linear in the histogram sizes plus the item limit. DFA/capacity construction has separate costs. Prefixes exceeding the byte limit are omitted because they cannot participate in a feasible completion. The runtime must retain every matching count whose combined prefix cost fits, not merely the count followed by the compiler's minimum-cost merge.

## Separating example

```json
{
  "type": "array",
  "items": {"type": "string", "pattern": "^(a|bb|ccc|d+)$"},
  "uniqueItems": true,
  "contains": {"const": "a"},
  "minContains": 1, "maxContains": 1,
  "minItems": 2, "maxItems": 3
}
```

At nine output bytes, `["a","d"]` and `["d","a"]` fit. At ten, `["a","bb"]` and `["a","dd"]` also become available, along with their reversals. The generator must preserve these alternatives. `["a","a"]` violates both uniqueness and the matching upper bound; `["d","bb"]` lacks the required match. These examples are exercised by end-to-end runtime tests.

## Runtime contract

After choosing total length and matching count, the runtime retains separate used-length histograms and excluded canonical wires for each partition. The partitions are disjoint, so a value cannot be duplicated across them. For each value hole, it reserves the cheapest distinct remaining values in both partitions and masks previously used wires. Generation performs this bounded bookkeeping, not schema solving or predicate validation.

After validation, the runtime updates the selected partition's histogram and exclusions. Item order remains selectable, and the value prompt receives the selected positive/negative predicate. Required-field predicates carry whole-item descriptive metadata when the canonical hole covers an entire record. Existing canonical-domain eligibility rules still apply; arbitrary object/array uniqueness is not introduced.

Before model work, the loader verifies nested domain metadata, recomputes capacities and cost tables, and checks that the two wire DFAs do not intersect. This verification has a separate load-time cost, including a reachable DFA product; it is not repeated per token. Forgeable overlap or incorrect cost/capacity metadata fails with `INVALID_ARTIFACT`.

The reservation rule does not accidentally discard longer feasible values. After reserving the other partition and punctuation, suppose the selected partition needs r+1 unused values within B bytes. Let C(r) be the sum of its r cheapest unused wire lengths. The current value receives B−C(r) bytes. If it is outside those r cheapest values, the reserved suffix is unchanged. If it is among them, the resulting total minimum cost is C(r+1), already known to fit. Conversely, every value with a feasible suffix fits this allowance. This exchange argument relies on canonical uniqueness and disjoint partitions; it is not a formal verification of the implementation.

Once total and matching counts are fixed, either partition with outstanding items can be emitted next: reordering a feasible completion changes neither uniqueness nor byte cost. This is why order remains a model choice without enumerating all complete assignments.

## Evidence

The OCaml unit test compares 163,800 table entries against exhaustive matching-count enumeration over small capacity sets, bounds, and budgets. It checks tied alternatives and insufficient saturation too. Existing uniqueness integration tests exercise the shared planner through the current compiler/runtime. See [the planner checkpoint](../experiments/results/pilot_20261126_distinct_costs/README.md). End-to-end evidence is in [the v31 checkpoint](../experiments/results/pilot_20261126_distinct_matching/README.md): exhaustive small arrays/orders/budgets, numeric partitions, whole-record equality, selected-predicate prompts, actual native token masks, and malformed-artifact rejection.

A read-only reanalysis of the cached array-keyword inventory found no explicit same-path `uniqueItems` + `contains` pair in its 312 recorded schema rows. This does not resolve interactions introduced by references or composition, and is not a fresh scan of the source schemas. We therefore claim no benchmark coverage gain from this infrastructure checkpoint. The combined constructor fulfills a declared-contract implementation task and remains an authored stress-test target. The exact inventory hash and counts are retained in the checkpoint.
