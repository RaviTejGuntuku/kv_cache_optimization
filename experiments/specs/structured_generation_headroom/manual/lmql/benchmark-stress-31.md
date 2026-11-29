# Task 31 — handwritten LMQL structure with completed-subtree checks

Original: `../../../20261108__schema_stress_24/schemas/benchmark-stress-31.schema.json`.

The native program emits the required root name/type/meta/data/canvas/scales/axes/marks/legend scaffold. It generates each complex value through upstream native JSON syntax constraints, then calls the explicitly handwritten case functions in `benchmarking/grammar_headroom/manual_lmql_case31.py`. It does not load or interpret a schema at generation time.

| Assertion | Enforcement |
|---|---|
| Root required keys/type and property uniqueness | Literal scaffold, native string regex and native key exclusions |
| Open objects, optional settings/brushes, arbitrary extra JSON | Native unbounded JSON helper and explicit optional-root dispatch |
| Exact data oneOf | Completed item checks count the actual inline, URL and source matches. URL/source fields with wrong types remain legal extras when another branch matches |
| Inline rows and required nonempty data/marks | Completed arrays checked for minimum lengths and child types |
| Nullable layout, nonnegative integers, nullable/string/number mark fields | Explicit typed checks; booleans remain distinct from numbers, integral JSON numbers are accepted |
| Axes, nested mark properties, scale enums and z bounds | Explicit required/member checks on completed subtrees |
| Singleton mark oneOf and unknown definitions/annotations | Rect assertions retained; unreferenced definitions and nonstandard `_format` add no restrictions |

**This is terminal semantic enforcement, not full prefix masking.** An invalid completed subtree raises `ManualConstraintDeadEnd`; the first attempt fails and stops, with its raw partial output retained. There is no retry, repair or value replacement. All legal data remain possible; no optional field, open member, empty array permitted by source, or genuine alternative is frozen away. Required root order, whitespace and JSON escaping follow documented canonical conventions.

Pinned upstream compilation passed. The independent original jsonschema oracle and handwritten checks agree on 28 targeted cases, including overlapping open alternatives, empty rows, integral floats, bool/number separation, nullable layout and numeric bounds. CPU native rejection checks exercise the actual program's first-attempt stop. Successful unrestricted generation of these complex subtrees is unmeasured; terminal checks may reject many attempts and are labeled in the study.

A positive complete-program CPU fixture also passed the original independent oracle. The top-level saved program and semantic checks were retained; an in-memory test copy of the stock JSON primitive intersected its existing native REGEX variables with singleton routes from manually constructed minimal field fixtures. The native syntax stack and key exclusions were unchanged. These fixtures are excluded from study prompts/results and do not replace the saved variable choices.
