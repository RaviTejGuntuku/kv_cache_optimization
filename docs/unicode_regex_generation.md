# Unicode wildcard and complemented classes

The anchored regular-expression subset now includes `.` and `[^…]`, including
`[^]`. This removes the last compilation blocker for the unchanged D14
DataPackage schema (`JSONSchemaBench-test/Github_hard/o84205`):

| Original pattern | Valid value | Invalid value |
|---|---|---|
| `^(.+)/(.+)$` | `text/csv` | `csv` |
| `^([^:]+:[a-fA-F0-9]+\|[a-fA-F0-9]{32})$` | `sha256:ab12` | `sha256:zz` |

The compiler partitions decoded characters by the predicates mentioned in the
pattern. All other Unicode scalars form one residual category. It compiles the
character automaton, intersects character-count bounds, then translates to a
canonical JSON-string byte DFA. Compact UTF-8 intervals exclude surrogates,
overlong encodings, and values beyond U+10FFFF. ASCII controls, quotes, and
backslashes use canonical JSON escapes. The finite residual-character byte DFA
is minimized before reuse, avoiding repeated large intermediate automata.

`minLength`/`maxLength` count Unicode scalar values; output budgets count bytes.
Dot excludes LF, CR, U+2028 and U+2029, matching ECMAScript without dotAll.
The runtime uses the existing DFA transitions and budget-aware token masks;
there is no runtime regex solver, candidate repair, or retry.

This is not full ECMAScript support. [Pattern search](regex_search_semantics.md)
now also supports unanchored and one-sided-anchored expressions. Lookarounds,
backreferences, and unsupported escape syntax still fail compilation explicitly.
Canonical serialization preserves string values, not every possible JSON spelling.
JSON Schema's regex guidance is in [Draft 2020-12 Core §6.4](https://json-schema.org/draft/2020-12/json-schema-core#section-6.4).

## Evidence

[Saved CPU evidence](../experiments/results/pilot_20261126_unicode_regex/)
includes ECMAScript-oracle comparisons, Unicode boundary tests, native token-mask
budget checks, and the original D14 valid/invalid fixture probes. Fixture steering
is not learned generation. The supplemental GPU manifest now has five original
schemas with authored requests (29 tasks including the unchanged primary 24).
No GPU result for this checkpoint is claimed.
