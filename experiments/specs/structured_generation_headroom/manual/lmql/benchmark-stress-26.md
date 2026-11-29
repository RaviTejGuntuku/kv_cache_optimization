# Task 26 — content queue config

Original: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-26.schema.json`; independent jsonschema 4.25.1 without FormatChecker. `$extends` and `_uniqueItems` are nonstandard annotations and impose no assertions. In particular account `name` remains an arbitrary additional value and arrays need not be unique.

| Requirement | Handwritten native encoding |
|---|---|
| Required accounts/boards; closed root and board records | Literal scaffold, required keys and explicit board optional choices |
| All optional account families and unknown account-family values | Model-selected known-family presence; unrestricted additional key/value tail |
| Required per-family fields; github min1 | Explicit field scaffold, family branches and native array control |
| Github/twitter string min3 | Shared decoded-codepoint bounded-string native query |
| Twitter patterned extra keys | Python key dispatch using original anchored pattern, including its final-LF case; bounded string for matching keys and Any otherwise |
| Boards min1; repo pattern and projectName min1 | Native array control, manually intersected JSON-string repo regex and bounded-string primitive |
| Optional labels and min1 label values | Presence choices, closed field set, bounded strings |
| schedulingTime exact timezone/region XOR plus format | Required format and exclusive native key choice; timezone [-11,13] integer+fraction control; full unanchored format-pattern semantics preserved |
| Sources type enum, optional columns, open source/column extras | Native finite regex, optional presence, decoded key dispatch for `^(source|target)$` including final LF; unrestricted extras otherwise |

Every open object remains open; optional fields and empty arrays remain choices except source minItems requirements. Canonical strings/key spellings and fixed key order/whitespace preserve decoded values. Query components use ordinary native Python SDK calls and include the full prior prompt/answer prefix.

Compilation and targeted native scalar-prefix probes passed. A tiny-Qwen CPU fixture with empty accounts and one required board validated against the original schema. Shared bounded-string corner fixtures passed for empty, astral-pair, lone surrogate and BMP control cases. Additional account-family, scheduling fractional-boundary and deep optional-source execution probes remain audit work; compilation and the minimal fixture do not establish exhaustive runtime coverage. No GPU run occurred.
