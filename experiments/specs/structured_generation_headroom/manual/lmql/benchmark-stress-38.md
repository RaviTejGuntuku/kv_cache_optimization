# Task 38 — handwritten LMQL scaffold with completed-config checks

Original: `../../../20261108__schema_stress_24/schemas/benchmark-stress-38.schema.json`.

The native program supplies all 15 required root keys, constrains scalar strings/enums and the closed binding/systemPopups records, and retains every optional root key. Complex arrays and objects use upstream native unbounded JSON syntax. Their assertions are handwritten ordinary control-flow checks in `benchmarking/grammar_headroom/manual_lmql_case38.py`; no schema is loaded or interpreted at generation time.

| Formal requirement | Encoding / check |
|---|---|
| Closed root and required scaffold | Literal keys, explicit model-selected remaining optional keys, native scalar constraints |
| Nested open configurations and arbitrary dictionary keys | Native arbitrary JSON with canonical key uniqueness; completed known-field assertions |
| Symbols type pattern plus minLength | Decoded string must start with tchmi: and have length >= 6 |
| Language string/array oneOf | Both disjoint alternatives retained, including empty strings/arrays |
| languagesForControls / languagesForFunctions | Additional values must be objects; their nested `languages` keyword is nonstandard and does not constrain a property named languages |
| Recursive trigger actions and values | Explicit handwritten branch checks; open extras, all action families, recursive success/error/actions and no author-imposed depth cap |
| Condition and parts alternatives | Required true/false values remain arbitrary JSON. parts retains actual overlapping anyOf semantics, including branches with no required keys |
| Symbol-expression finite backreference | Original Python pattern checked on decoded strings, including its actual final-newline behavior |
| Empty arrays, optional properties, bounds and closed subrecords | Explicit per-case checks preserve all original assertions and optional choices |

**Complex semantic assertions are checked at completed-subtree boundaries, not prefix masked.** Failure raises `ManualConstraintDeadEnd` and stops the first measured attempt; no retry, repair or output substitution occurs. Every legal decoded data value remains admitted. Canonical serialization changes spelling/order only. No gold values or fixed easy action branch are supplied.

Pinned native compilation passed. The handwritten checks and original oracle agree on 45 targeted cases covering action alternatives, open overlapping condition parts, arbitrary required true/false values, symbol backreferences/final newline, empty language maps, ignored nonstandard vocabulary, type prefixes, bounds and closed records. Native scalar derivative checks retain every scale mode and symbolError choice. CPU native rejection checks verify terminal-stop behavior; successful study-model generation is unmeasured. This case must be labeled terminal-check LMQL, not full prefix enforcement.

A positive complete-program CPU fixture also passed the original independent oracle. The top-level saved program and semantic checks were retained; an in-memory test copy of the stock JSON primitive intersected its existing native REGEX variables with singleton routes from manually constructed minimal field fixtures. The native syntax stack and key exclusions were unchanged. These fixtures are excluded from study prompts/results and do not replace the saved variable choices.

Draft4 integer semantics are checked separately from the newer-dialect case40 helpers: websocket integer fields reject integral Python floats such as 1.0 under the selected original oracle. The optional literal property `$schema` is escaped when constructing native key alternatives. Both corners have targeted probes.
