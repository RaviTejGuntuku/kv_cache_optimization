# Regular contains predicates

`contains` / `minContains` / `maxContains` now support constructible regular predicates over nonfinite string items. The compiler constructs two exact languages: the item language intersected with the predicate, and the item language minus the predicate. The existing matching-count planner then schedules values from those languages.

```json
{"type":"array","items":{"type":"string"},"contains":{"pattern":"^primary_"},"minContains":1,"maxContains":1,"minItems":2,"maxItems":2}
```

Both `["primary_a","other"]` and `["other","primary_b"]` are possible. Two matching strings or no matching strings are forbidden. A length predicate such as `{"minLength":2}` works through the same construction. A required string field in supported record items can also be partitioned, preserving the other record fields.

## Ahead-of-time construction

A reachable product of the item DFA and predicate DFA computes both accepted languages. Once the predicate DFA reaches a rejecting dead state, the item DFA can continue in the nonmatching partition; this is essential for Unicode values when the predicate uses only ASCII characters. Empty partitions are detected before generation. No list of matching strings is enumerated.

Product construction costs O(A×B×alphabet-size) in the worst case for input DFA state counts A and B. Regex-to-DFA construction can itself grow exponentially in regex size. The new runtime work is metadata handling only: the existing planner selects a feasible matching count, reserves remaining item costs, and uses ordinary value DFA masks. No regex search, SAT solver or retry loop is added during item generation.

## Model contract

Finite matching sets retain their existing option-set prompts. Regular predicates carry `matching_schema` metadata instead. The deterministic template asks how many items should satisfy that schema, then whether each item should satisfy it, subject to feasibility masks. For record predicates it names the relevant required field. The model answers option indices; the selected value hole is restricted to the corresponding precompiled language. Each subsequent value question now receives `selected_contains_constraint`: the predicate for a matching branch, or its `not` form for a nonmatching branch. This also applies to forced choices. It is scoped to the exact item/field path and does not leak into unrelated record fields or the generated JSON. Finite-set predicates use an `enum` schema. The selected value constraint is distinct from the partition question, including when the value itself is a finite option choice.

The protocol requires matching **value-plan-v30** compiler/runtime binaries. The predicate schema is descriptive metadata for the model and fixture steering; the production runtime enforces the compiled partitions rather than invoking a JSON Schema validator.

## Limits and evidence

This path requires string items (or a supported required string field) and predicates lowering to a single string/regular-string constructor (or its shared call). Combining it with `uniqueItems` now uses the [canonical distinct matching constructor](unique_matching_construction.md), subject to that constructor's eligibility rules. Separate union-plan alternatives are not yet combined into this DFA path. Mixed string/non-string item domains, optional controller fields and richer record predicates remain explicit construction gaps. Numeric predicates now have a [corresponding numeric partition constructor](numeric_contains_partitions.md). A predicate with only `pattern` does not imply string type in JSON Schema, so the compiler does not silently specialize arbitrary mixed-type item arrays to strings.

Tests compare all small sampled item orders/counts against the independent validator, including Unicode, length predicates, empty/full partitions, exact byte budgets, record payload preservation and count/partition prompt metadata. Evidence: `experiments/results/pilot_20261126_regular_contains/`. The unchanged authored policy audit now compiles 22/26 examples; this is not benchmark coverage or full-feature certification. No v30 GPU comparison is claimed.
