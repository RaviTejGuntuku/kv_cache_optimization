# AOT finite exclusions from string domains

The compiler now supports string domains with `not: {const: ...}` or
`not: {enum: [...]}` even when the base domain is infinite. Length constraints
and supported regular patterns remain enforced. Non-string values in the
exclusion list do not remove strings.

Example:

```json
{"type":"string","pattern":"^[ab]{1,2}$","not":{"enum":["a","ab"]}}
```

The remaining values are `b`, `aa`, `ba`, and `bb`. The compiler preserves all
four. If the exclusion exhausts a finite string language, it reports
`UNSATISFIABLE_SCHEMA`; if its new shortest value exceeds the byte budget, it
reports `NO_INSTANCE_WITHIN_LIMITS`.

## Implementation

The AOT pass builds a trie of excluded **canonical JSON string wires** and walks
its reachable product with the base DFA. It removes accepting states for excluded
complete values. Once a prefix diverges from the trie, only the base DFA state
matters. Unicode and JSON escaping use the existing canonical string codec, so
alternate spellings cannot circumvent decoded-value equality.

For an existing DFA with S states and excluded wires of total byte length L,
the reachable product has at most S plus the number of trie prefixes: a trie
prefix determines a unique base state. Building the result visits outgoing byte
transitions of these states. This excludes the cost of building the base DFA;
bounded-length/regex compilation retains its existing AOT costs. No accepted
string language is enumerated.

The result is an ordinary `Regular_string` plan. The C++ runtime and token mask
engine need no new instruction or dynamic exclusion structure. Min/max wire
costs are recomputed from the resulting DFA before execution.

## Evidence and limits

`implementation/tests/test_string_exclusions.py` compares generation acceptance
with an independent validator for Unicode, controls, quotes, backslashes,
regular languages, finite exclusions, length bounds, and byte budgets. A native
mask-server test rejects tokens completing excluded strings and checks that a
shared prefix remains available only when a valid continuation fits the token
budget.

This is a prerequisite for the nonmatching side of nonfinite `contains` arrays.
Standalone subtraction does not implement those arrays or arbitrary non-string
exclusions. The subsequent [v26 matching-array constructor](nonfinite_matching_arrays.md)
uses this component and now accepts original D19.
No new GPU completion or serving-performance result is claimed.
