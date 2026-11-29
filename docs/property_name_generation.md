# Property-name generation

`propertyNames` constrains every object key as a string. It does not constrain the associated value, declare the key, or require a field to exist. The compiler now handles two exact cases using existing constructors.

| Case | Compilation | Example |
|---|---|---|
| Closed record with named fields | Evaluate each known name against the rule; remove forbidden optional fields; reject a forbidden required field | Properties `yes: string`, `NO: boolean`, `additionalProperties: false`, name pattern `^[a-z]+$`: allow `{}` and `{"yes":"x"}`; forbid `{"NO":true}` |
| Additional-field-only object | Specialize the name rule to strings and compile its complete supported language into a key DFA | Name pattern `^[a-z]+$`, additional values `string`: allow `{"abc":"x"}`; forbid `{"ABC":"x"}` and `{"abc":true}` |

The second case supports the existing constructible string predicates, including regular patterns, length bounds, finite enums, and finite exclusions. Non-string alternatives in an enum cannot become object keys. An empty key language admits the empty object when no property-count/required-field constraint forbids it. Unicode key length counts scalars; budgets count JSON UTF-8 bytes.

The dictionary runtime already masks duplicate keys, preserves every affordable available key, and reserves enough output bytes for the selected field value. There is no new runtime instruction, retry loop, artifact version, or solver. Closed-record filtering is entirely compile-time work. Additional-field key generation uses existing DFA/token-mask costs.

## Remaining combinations

Named properties mixed with filtered open additional keys, required dynamic keys, property-count constraints on these dictionaries, and combinations with `patternProperties` remain explicit `CONSTRUCTION_UNAVAILABLE` errors. They are implementation gaps rather than new policy exclusions. Closed records can still use their existing supported dependency machinery after filtering. The compiler does not silently drop an unsupported sibling assertion.

The existing dictionary prompt exposes the pattern and compiled key mask; richer key-rule descriptions remain prompt-interface work. Conformance is enforced by the complete key DFA, including bounds or exclusions not expressible by the displayed pattern alone.

## Evidence

`implementation/tests/test_property_names.py` checks native reachability against the independent JSON Schema validator with its ECMAScript regex adapter. It covers valid/invalid names and values, finite-key permutations, Unicode lengths, byte budgets, forbidden required keys, empty key domains, non-object applicability, finite exclusions and rejected combinations.

The unchanged 26 authored policy probes now compile 20 examples, with 6 unavailable. This is not a benchmark coverage percentage or a claim that all `propertyNames` combinations work. Results and source identity are recorded in `experiments/results/pilot_20261126_property_names/`. No GPU comparison was run at this checkpoint.
