# Draft-04 integer wire compatibility

The checked Draft-04 adapter now supports positive integer fields and array items
through a digits-only numeric DFA. Draft-04 defines an integer as a JSON number
without fraction or exponent syntax; Draft 2020-12 instead uses mathematical
integrality. See [Draft-04 core §3.5](https://json-schema.org/draft-04/json-schema-core#rfc.section.3.5).

| Schema / limit | Supported output | Excluded output |
|---|---|---|
| Draft-04 `{"type":"integer","minimum":1000,"maximum":1000}`, four bytes | `1000` | `1e3`, `1000.0` |
| Same schema, three bytes | Compilation reports no instance within limits | No shortened exponent substitution |
| Modern integer schema with the same bounds, three bytes | `1e3` | — |
| Draft-04 unique integer array or supported closed record array | Canonical integer digits | Exponent aliases |

`Numeric_language.integer_wire` is a typed compiler policy. AOT compilation removes
non-integer-spelling transitions from the exact numeric language and recomputes
minimum byte cost. The original numeric value constraints and declared precision
profile still apply. Canonical uniqueness uses this same integer language rather
than rebuilding a shorter scientific-notation language.

Serving uses the existing native DFA masks: no numeric reformatting, arbitrary-
precision arithmetic, or retry is added at runtime. Tests verify that exponent
and decimal-point tokens are masked before generation, and that all values in
small exact integer profiles remain available.

## Conservative boundary

This is not complete Draft-04 integer support. The compiler rejects integer type
assertions inside finite literal domains, general applicator compositions,
negation, and mixed type arrays while their lexical semantics remain unimplemented.
The guard follows static references in the schema graph, so aliases cannot hide
these contexts. Ordinary presence-only alternatives do not change integer wire
semantics and remain accepted. These restrictions apply to the legacy adapter;
modern Draft 2020-12 behavior is unchanged.

At the integer-wire checkpoint, D14's original `bytes` field compiled, but the whole schema remained unsupported
because `^(.+)/(.+)$` needs regex wildcard support; its hash field also contains a
negated character class. Supplemental acceptance was 18/25 at that
checkpoint. [Subsequent Unicode regex support](unicode_regex_generation.md) now
compiles the whole unchanged schema and raises supplemental compilation to 19/25.
