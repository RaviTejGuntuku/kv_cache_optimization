# Closed-record property counts

The compiler supports `minProperties` and `maxProperties` on closed independent records, including nonfinite field values and local `propertyNames` filtering. The learned model still chooses optional fields and their values. Compilation does not select one convenient subset or enumerate all subsets.

For example:

```json
{"type":"object","properties":{"email":{"type":"string"},"phone":{"type":"string"},"website":{"type":"string"}},"additionalProperties":false,"minProperties":1,"maxProperties":2}
```

Any one or two fields may be present. `{}` and objects containing all three are forbidden. All permitted combinations and values remain reachable within declared generation limits. Required fields count toward the bounds; forbidden optional fields do not provide capacity.

## Compilation and execution

A typed `Counted_object` plan carries the record and a completion-cost table. Entry `(i,c)` is the least suffix cost starting at field `i`, with `c` fields already emitted. The recurrence compares omit/include for optional fields; required fields only admit inclusion. Terminal entries allow counts within the requested interval. Costs include JSON key/value syntax and commas; braces are added once.

For `n` fields, table construction and storage are O(n²). At runtime each presence decision uses constant-count table lookups to filter include/omit. Each value receives the remaining byte budget after reserving a feasible suffix. This prevents a long early string from consuming bytes needed to reach the minimum count. No SAT solver, subset enumeration, validation-and-retry, or runtime dynamic programming is introduced into generation.

The cheapest suffix is used only as a reservation bound. It is not emitted as a predetermined witness. Every target instance fitting the budget has an actual suffix at least as expensive as the minimum table entry, so its choices remain permitted at each step, assuming the child plans preserve their supported languages.

Artifact loading independently recomputes the O(n²) table and checks it before execution. This is load-time validation, not a claim of zero runtime preparation cost. The new operation requires matching **value-plan-v29** compiler/runtime binaries; older artifacts are rejected.

## Current limits

Open objects, count/dependency combinations and count/conditional combinations are still construction gaps. Counted records cannot yet be converted to canonical object-uniqueness automata or used as nonfinite record-matching partitions. These limitations are explicit errors, not weakened assertions or new policy exclusions. Finite root enums continue through their existing exact filtering path.

An impossible count is rejected. If a field was unavailable only because of declared generation limits, the diagnostic remains `NO_INSTANCE_WITHIN_LIMITS` rather than claiming the original schema is globally unsatisfiable.

## Validation

`implementation/tests/test_object_counts.py` enumerates the complete generated languages of small records across required sets, count bounds and byte budgets. Additional probes cover nonfinite values, key filtering, empty objects, non-object type alternatives, corrupted artifact tables and a 30-field record with a 31×31 table. Evidence is in `experiments/results/pilot_20261126_object_counts/`.

The unchanged 26 authored policy probes now compile 21 examples, leaving five unavailable. This is not benchmark coverage or whole-feature certification. No v29 GPU comparison has been run.
