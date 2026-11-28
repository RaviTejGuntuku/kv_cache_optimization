# Unicode regex search in the independent validator

The compiler and production runtime do not use this validator to choose or repair generated values. It is a test/evaluation oracle built from Python `jsonschema`, exact decimal arithmetic, and Node's Unicode regex matcher.

Node v25.2.1 reports an unanchored `new RegExp("\\B", "u")` match in `"a😀a"`. Its reported position lies between the emoji's UTF-16 surrogate code units. At every actual code-point boundary, the neighbors have different word status, so no non-boundary assertion should succeed. Sticky matching at positions 0, 1, 3, and 4 returns no match.

The [ECMAScript RegExpBuiltinExec algorithm](https://tc39.es/ecma262/multipage/text-processing.html#sec-regexpbuiltinexec) advances unsuccessful Unicode searches using [AdvanceStringIndex](https://tc39.es/ecma262/multipage/text-processing.html#sec-advancestringindex), which advances by the current code point's UTF-16 width. [Boundary assertions](https://tc39.es/ecma262/multipage/text-processing.html#sec-runtime-semantics-compileassertion) compare the neighboring characters' word status. We therefore treat the observed interior-surrogate search result as an engine discrepancy, not a generation requirement.

The oracle now uses Node's sticky Unicode matcher (`uy`) at every valid code-point position, including the end. This retains the independent matching implementation and preserves original input context for anchors/lookaround; it does not slice strings or reuse the compiler's automata. No production generation code calls this search loop.

Tests cover empty input, supplementary characters, ordinary consuming searches, anchors, and both `pattern` and `patternProperties`. The raw native/sticky-search comparison is retained in [the evidence](../experiments/results/pilot_20261126_word_boundaries/oracle-discrepancy.json). Historical results are not rewritten; future evaluations use this corrected search procedure.
