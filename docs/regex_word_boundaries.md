# Word-boundary assertions

`pattern` now supports `\b` (word boundary) and `\B` (non-boundary) within the existing regular fragment. No runtime regex engine or artifact-format change is required.

```json
{"type":"string","pattern":"\\bcat\\b"}
```

This accepts `"cat"`, `"a cat!"`, and `"écaté"`; it rejects `"cats"` and `"scat"`. Under the existing Unicode/no-case-folding regex policy, word characters are ASCII letters, digits, and underscore. Thus `é` is non-word. Boundary assertions consume no characters and do not contribute to string length.

## Compiler construction

The regex AST represents each assertion explicitly. The decoded-character NFA retains assertion edges separately from consuming and ordinary epsilon edges. Determinization records the previous character's word status. Before consuming the next character, closure follows assertions whose condition holds for those two neighbors. End-of-input uses a non-word sentinel; start-of-input does too.

This construction supports assertions inside alternatives and groups, including repeated nullable groups. Direct quantification of an assertion (`\b*`) is invalid syntax. Inside a character class, `\b` remains the backspace character; it is not a boundary assertion.

Assertions are eliminated before the decoded automaton is converted into canonical JSON UTF-8 wire transitions. Length constraints and byte/token completion budgets then use the existing machinery. The previous-word bit adds at most a factor of two to the subset-state bound; regex determinization can still be exponential in NFA size. All this work is ahead of time. Runtime consumes an ordinary DFA without boundary-specific logic.

## Verification and limits

Tests compare small strings and Unicode examples against an independent ECMAScript matcher with code-point-aware search. See [the oracle correction](ecmascript_validation_oracle.md) for a retained Node zero-width-search discrepancy. Tests also cover empty languages, length bounds, native runtime rejection, all feasible continuations for a small token vocabulary, `contains` partitions, and key filtering.

Other regular-syntax implementation gaps, including internal anchors and encoded regex literals, remain explicit errors. Unicode property escapes and backreferences are not added. A passing boundary example does not establish support for every regular expression or every schema combination.

Evidence: [word-boundary checkpoint](../experiments/results/pilot_20261126_word_boundaries/README.md). No GPU comparison is claimed by this CPU checkpoint.
