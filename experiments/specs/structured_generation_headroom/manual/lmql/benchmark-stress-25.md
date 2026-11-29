# Task 25 — token list, native syntax plus terminal guards

Original: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-25.schema.json`. Draft-07 oracle: jsonschema 4.25.1 without FormatChecker.

The handwritten program supplies required root keys and punctuation, generates a length-bounded name and typed native JSON components, and retains arbitrary optional/extension root fields. `benchmarking/grammar_headroom/manual_lmql_case25.py` checks each completed named component. It contains no schema loader, generic schema interpreter, replacement mask engine, validator dependency or retry.

| Requirement | Enforcement |
|---|---|
| Required root name/timestamp/version/tokens | Native literal scaffold |
| Name 1–30 decoded codepoints | Native handwritten bounded-string control flow, retaining astral/surrogate/control cases |
| JSON syntax and chosen object/array component root | Native handwritten JSON queries |
| Root name pattern; closed version and nonnegative version counters | Completed-component guards |
| Tokens 1–10000; optional tokenMap 1–10000 | Completed-component guards |
| Closed token records, required fields, chainId/decimals bounds | Completed-component guards |
| Address, name and symbol patterns/length intersections | Handwritten `re.search` and decoded `len`; empty name/symbol alternatives retained |
| Tags and tag-definition patterns/lengths/bounds | Completed-component guards, preserving Unicode `\w` and `$` final LF behavior |
| Extension property names, max ten properties at each defined level | Handwritten guards; exactly the schema's two nested extension-object alternatives, not invented arbitrary depth |
| Extension string/number/boolean/null alternatives | Handwritten guards, retaining every primitive branch |
| Keywords max20 and uniqueness | Decoded string equality, separate from token tags (which are not unique) |
| Open root values and optional presence | Native generated keys/value choices; known optional fields dispatched and guarded |
| Format annotations | Nonasserting; timestamp/logo URI are strings without format checks |

Most schema semantics are **completed-value guards**, not prefix masks. An invalid completed component raises `ManualConstraintDeadEnd`, terminates the first attempt and counts as `constraint_failure`. There is no repair or retry. This weaker generation guidance must remain visible in the comparison.

Canonical root order/whitespace and shared JSON string convention preserve decoded values. Program compilation passed. Independent validator mutation probes passed for versions, tag/extension identifiers, extension primitives and depth, extension maps, tag definitions and complete tokens, including Unicode and final-LF patterns. Explicit probes preserve duplicate token tags and reject duplicate keywords. Actual native tiny-Qwen execution propagated the guard failure for a completed invalid version and stopped the first attempt. No GPU execution occurred.

A completed whole-program positive CPU fixture also passed through the actual native LMQL runtime, full-prefix SDK transport and saved terminal guards, then validated against the original independent oracle. Its minimal data was handwritten, and test-only lexical choices intersected every saved native JSON primitive constraint. The two-case check passed in 119.184 seconds with the approved aggregate 4096 model-token budget; an earlier 2048-token court fixture limit exhausted native speculative work. These are interface checks, not benchmark attempts or GPU performance results.
