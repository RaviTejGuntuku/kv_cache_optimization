# Finite numeric exclusions

The compiler now handles finite numeric `not`/`enum` and `not`/`const` exclusions within supported numeric representations. With explicit numeric limits, this includes general number and integer domains, exact bounds and `multipleOf`.

```json
{"type":"number","minimum":0,"maximum":3,"not":{"enum":[1,2]}}
```

Zero, 0.5, 1.5 and 3 remain allowed. The values 1 and 2 are excluded regardless of supported spelling: `1`, `1.0`, `1e0` and `10e-1` all denote the same excluded value. Booleans are not numbers; excluding `true` does not exclude 1.

## Construction

Each excluded decimal is represented exactly in the OCaml typed numeric domain. The compiler constructs an equality language for that value under the same numeric representation limits, then subtracts it from the base DFA. This operates on accepted wire languages rather than removing one convenient textual spelling. Minimum/maximum completion-byte metadata is recomputed for the remaining language.

The typed numeric plan retains its exclusions. Canonical generation for `uniqueItems` intersects its one-wire-per-value language with the restricted numeric language, preventing excluded values from being reintroduced or counted toward distinct capacity. For integer items in [1,3] excluding 2, distinct capacity is two: `[1,3]` and `[3,1]` are possible, while a three-item unique array is unavailable within those limits.

All subtraction and exact decimal work happens at compilation. Runtime uses the existing numeric DFA and token masks; there is no new model branch, retry loop or runtime exclusion search. Artifact version remains v30. DFA product sizes determine compilation cost; no claim of universally cheap compilation is made.

## Limits and diagnostics

An unprofiled primitive `number`/`integer` plan is not silently replaced with a narrower representation. Nontrivial exclusion from that plan requires explicit numeric limits. Existing bounded numeric DFA constructors can also subtract values when their equality constructor is available. Exclusions irrelevant to the value type preserve the original plan, including its representation choices.

If subtraction empties a profile-limited domain, the compiler returns `NO_INSTANCE_WITHIN_LIMITS`; it does not claim that the original unrestricted JSON Schema is globally unsatisfiable. Unsupported constructor cases return explicit compilation errors. Numeric matching predicates for `contains` now use the [numeric partition constructor](numeric_contains_partitions.md).

## Evidence

`implementation/tests/test_numeric_exclusions.py` checks complete small profile languages against an independent validator, alternate spellings, fractional neighbors, large exact integers, canonical distinct capacity, type unions, empty profiles and clean no-profile behavior. Evidence: `experiments/results/pilot_20261126_numeric_exclusions/`.

The unchanged 26 authored policy probes now compile 23 examples, leaving three unavailable. This is not benchmark coverage or full policy certification. No GPU comparison was run for this checkpoint.
