# Constant matching predicates

The compiler resolves constant `contains` predicates in the typed normalization
pass. This applies to arbitrary supported item domains, including unrestricted
strings, objects, and tuples; no matching decisions or counters remain at runtime.

| Input schema | Exact reduction for arrays | Example |
|---|---|---|
| `{"type":"array","contains":true,"minContains":2,"maxContains":3}` | Intersect item-count bounds with 2–3 | `["a",{}]` is valid; `["a"]` is not |
| `{"type":"array","contains":false,"minContains":0}` | Remove matching assertions | `[]` and `["a",{}]` are valid |
| `{"type":"array","contains":false}` | Unsatisfiable: default `minContains` is 1 | No array is valid |
| `{"contains":false}` | Exclude arrays only | `null`, `3`, and `{}` remain valid |

An empty or annotation-only matching schema also matches every item. For
`contains: true`, the resulting lower bound is `max(minItems, minContains)` and
the upper bound is `min(maxItems, maxContains)`, with ordinary defaults. For
`contains: false`, a positive required match count is impossible; otherwise
matching bounds disappear. Other assertions, including `uniqueItems`, remain.

The rewrite runs only after the array type has been selected. It must not turn
an untyped schema into a globally false schema, since array keywords do not
constrain non-arrays. It does not attempt to prove arbitrary predicates constant.
Nonconstant matching predicates retain their existing implementation boundaries.

Tests enumerate small finite languages and exercise nonfinite string items,
uniqueness, positional tuples, annotation-only predicates, non-array alternatives,
default match counts, and exact byte-budget boundaries. `contains: true` with
string items needs at least four output bytes (`[""]`); a three-byte limit reports
`NO_INSTANCE_WITHIN_LIMITS`, not global unsatisfiability. CPU results are saved in
[the checkpoint directory](../experiments/results/pilot_20261126_constant_contains/).
