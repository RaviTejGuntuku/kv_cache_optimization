# Nonfinite matching arrays (artifact v26)

The compiler and C++ runtime now support arrays whose item domain is nonfinite
and whose `contains` predicate has a complete finite set of matching strings.
`minContains`, `maxContains`, `minItems`, `maxItems`, item constraints, and the
output byte budget remain simultaneous constraints. Unique matching arrays and
non-string/general predicates still require separate constructors and fail
explicitly when unsupported.

For example:

```json
{"type":"array","items":{"type":"string"},
 "contains":{"enum":["red","blue"]},
 "minContains":1,"maxContains":2,"maxItems":3}
```

`["red","other"]` and `["other","blue","red"]` are valid.
`["other"]` has too few matches; `["red","blue","red"]` has too many.
When `items` is absent, nonmatching items can be any other JSON value, including
numbers, objects and nested arrays. A nested occurrence of `"red"` is not itself
a matching outer array item.

## Compilation

1. Evaluate the finite predicate candidates exactly ahead of time.
2. Intersect those candidates with the item schema to build the matching plan.
3. Subtract matching strings from the item plan to build its complement. String
   subtraction uses the AOT DFA transformation; other JSON types remain intact.
4. Calculate partition minimum costs and feasible length/match-count bounds.
   Reject impossible constraints or insufficient byte budgets explicitly.

The typed IR has `Partitioned_array`, holding the two optional item subplans,
length bounds, match-count bounds, and minimum cost. No arbitrary witness is
selected. The schema and the set of feasible output alternatives are preserved
within the declared generation limits. Native artifact checks recursively
recompute child costs and validate the structural bounds; semantic partition
correctness is an invariant of compilation, not an independent proof checker.

## Runtime and model handoff

- Choose a feasible total length.
- Choose a feasible number of matching items.
- At each position, choose matching or nonmatching when both remain feasible.
- Execute that partition's item plan, reserving enough bytes for the remaining
  required matching/nonmatching items and punctuation.

Both item values and their order remain model decisions. Membership follows from
the selected subplan, so the runtime decrements a counter without invoking a
schema validator or solver. There are no retries. Remaining-item cost is simple
arithmetic using each partition's minimum cost. Count-option construction is
linear in the feasible count range, as in the existing finite matching-array
implementation; whole-array assignments are never enumerated.

Artifact version is **v26**. Older frozen v25 runs remain separate evidence.
The new `contains_partition` handoff describes the matching set and asks the
model which partition this item belongs to. Fixture steering uses that metadata
only in CPU probes; it does not supply a reference instance to a learned model.

## Evidence

`implementation/tests/test_partitioned_arrays.py` checks small arrays against
an independent validator across three byte budgets, all JSON types in the other
partition, empty matching/nonmatching partitions, contradictory matching
predicates, infeasible budgets, and malformed artifact costs.

It also exercises the unchanged original **D19 STAC schema** from the supplemental
corpus. That schema is now accepted: supplemental compiler acceptance is **17/25**.
Three intended-success corpus cases remain blocked (D12, D14, D17). This is CPU
conformance evidence; no new GPU completion or serving-speed result is claimed.
