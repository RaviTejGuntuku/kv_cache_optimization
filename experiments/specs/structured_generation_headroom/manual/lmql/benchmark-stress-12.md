# Task 12 — court decision, native syntax plus terminal guards

Original: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-12.schema.json`. Draft 2020-12 oracle: jsonschema 4.25.1 without FormatChecker.

The root program hand-emits all five required keys, separators and closing brace. Each named component is generated as a native arbitrary JSON object or array, then checked by `benchmarking/grammar_headroom/manual_lmql_case12.py`. That file contains handwritten, per-record assertions; it loads no schema and uses no validator library or generic schema interpreter. Native Python SDK query calls preserve the complete prompt/reasoning and accumulated final text; their returned string is inserted verbatim. There is no repair or retry.

| Requirement | Enforcement |
|---|---|
| Root object, required five keys, closed root | Native literal scaffold |
| JSON syntax and typed component root | Upstream native REGEX and handwritten JSON syntax query |
| Required/optional child fields and closed objects | Completed-component handwritten checks; every optional key remains generatable |
| Person/company and law ID/string exact alternatives | Handwritten exclusive key-presence checks plus each branch's assertions |
| Duration length/indefinite exact alternative | Closed two-key object, exactly one present; boolean false remains legal |
| String types, patterns, codepoint lengths, enums | Handwritten checks using Python `re.search` and `len`, matching the independent oracle's semantics |
| Integer types/bounds, array bounds and child records | Handwritten checks; booleans excluded from integers, integral JSON numbers admitted |
| Formats, descriptions | Nonasserting; dates/emails remain unrestricted strings |

All formal assertions below the root are completed-value guards, **not prefix masks**. The native model can therefore reach an invalid completed component. A failing check raises `ManualConstraintDeadEnd` and ends the first attempt with `constraint_failure`; it is a failed main attempt, not a retry or successful constrained output. No output is silently repaired.

Canonical whitespace/key order at the root and the shared JSON serialization convention preserve decoded data values. Child optional keys, unbounded arrays and both alternatives remain possible. In particular descriptions about nullable IDs, IDs' meaning or conditional explanatory text do not add assertions. `varighet` is closed in the actual source.

CPU: upstream compilation passed. Independent original-schema validator probes cover 23 manually constructed record/branch examples and recursive targeted type/key/item mutations, including optional reaction trees, both person/company and law branches, Unicode, bounds, and pattern final-newline behavior. Actual native tiny-Qwen execution of `{}` for `forsendelse` propagated the terminal guard exception and stopped the first attempt. These checks establish tested guard agreement and exception propagation, not generated benchmark accuracy or exhaustive equivalence. No GPU run occurred.

A completed whole-program positive CPU fixture also passed through the actual native LMQL runtime, full-prefix SDK transport and saved terminal guards, then validated against the original independent oracle. Its minimal data was handwritten, and test-only lexical choices intersected every saved native JSON primitive constraint. The two-case check passed in 119.184 seconds with the approved aggregate 4096 model-token budget; an earlier 2048-token court fixture limit exhausted native speculative work. These are interface checks, not benchmark attempts or GPU performance results.
