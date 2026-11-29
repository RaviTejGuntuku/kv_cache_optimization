# Remaining compiler contract work

This audit tests 26 authored, isolated examples from the selected support policy. It is not a benchmark coverage estimate, full feature certification, or a change to the agreed policy. The frozen 30-task GPU set is unchanged. Exact schemas and compiler diagnostics are in [the results](../experiments/results/pilot_20261126_policy_audit/results.json).

All 26 isolated examples now compile, including [combined uniqueness and matching](unique_matching_construction.md). The original audit is retained; updated responses are in [the v31 checkpoint](../experiments/results/pilot_20261126_distinct_matching/policy-audit.json). This does not establish that all feature combinations in the selected policy are implemented. The priorities below remain relevant.

| Policy example | Current result | Diagnostic |
|---|---|---|
| Finite object/array values | Compiles this example | — |
| Exact decimal bounds and multipleOf | Compiles this example | — |
| Unanchored regular search | Compiles this example | — |
| Complement escape | Compiles this example | Finite/cofinite character-set algebra |
| Regular word boundary | Compiles this example | Typed assertions eliminated during decoded-character determinization |
| Unicode regex literal | Compiles this example | Scalar literal/range decoding |
| Closed object property counts | Compiles this example | Independent records; open/dependent count combinations remain pending |
| Regular key filtering | Compiles this example | Closed records and additional-field-only objects; mixed named/open keys remain pending |
| Disjoint prefix key languages | Compiles this example | — |
| Deterministic conjunction | Compiles this example | — |
| Independent union | Compiles this example | — |
| Disjoint type alternatives | Compiles this example | — |
| Finite controller | Compiles this example | — |
| Presence dependency chain | Compiles this example | — |
| Finite string exclusions | Compiles this example | — |
| Finite numeric exclusions | Compiles this example | Exact subtraction within supported numeric representations; canonical exclusions preserved |
| Positional tuple | Compiles this example | — |
| Unique string items | Compiles this example | — |
| Regex matching predicate | Compiles this example | String items and supported required string fields |
| Numeric matching predicate | Compiles this example | Exact numeric DFA partitions under declared representation limits |
| Unique strings plus one finite matching predicate | Compiles this example | Disjoint canonical domains, exact capacities, and scoped duplicate masks |
| Static local reference | Compiles this example | — |
| Local unevaluatedProperties closure | Compiles this example | Branch-dependent annotation scope remains unsupported |
| Local unevaluatedItems closure | Compiles this example | Contains/branch-dependent annotation scope remains unsupported |
| Format annotation | Compiles this example | — |
| Content annotations | Compiles this example | — |

## Next implementation priorities

1. **Static closure:** local reductions are implemented. Extend exact evaluated-location analysis to deterministic composed schemas without weakening annotation scope.
2. **Object constraints:** open-object counts, count/dependency combinations and mixed named/open key filtering. Independent closed-record counts and local key filtering are implemented.
3. **Collection partitions:** audit broader supported combinations. Regular string/numeric partitions and [uniqueness combined with one constructible matching predicate](unique_matching_construction.md) are implemented. Separate mixed-type union plans, optional matching fields and richer record predicates still need review; arbitrary object/array uniqueness is not added.
4. **Value adapters:** remaining regular syntax, including internal anchors and encoded regex literals. Word boundaries, numeric finite exclusions, complement escapes and Unicode literals are implemented within documented constructor limits.

This ordering does not defer the prepared GPU comparison: that should run as soon as the new billed session is approved. GPU completion, baseline differences and serving performance remain unverified for v31. The policy also contains combinations not represented by these 26 examples; a passing row is deliberately not a whole-feature checkmark.

## GPU state checked during audit

The maintained lifecycle tool reports pod `hkxyslvwqschyg` as `EXITED`, without SSH. The launchd guard remains loaded at a 300-second interval; its last exit code is 1 because the stopped pod has no recorded tracked stop/sync state. The stop-session implementation deliberately retains disk when no completed sync was recorded. No pod was created, resumed, deleted, or billed by this audit. New-session approval remains pending.
