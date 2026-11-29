# Task 28 — handwritten Eiffel event

Original: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-28.schema.json` (draft-04). Oracle: jsonschema 4.25.1 without FormatChecker.

| Requirement | Native encoding |
|---|---|
| Required meta/data/links; closed objects | Literal scaffold and explicit optional-field branches; no extra-key branch |
| Required meta ID/type/version/time | UUID REGEX, singleton literal type/version, native integer REGEX |
| UUID pattern `$` semantics | Canonical lowercase hexadecimal UUID plus optional encoded final LF; version/variant ranges preserved |
| All verdict/conclusion enum values | Native finite REGEX alternatives |
| Optional tags/source/security; description/metrics/logs/customData | Every field has a model-selected presence choice; source and serializer/security nesting supplied explicitly |
| Unbounded arrays including empty | Native control flow selects empty or iterates until close; no invented limit |
| Metric/customData value object/string/array/number alternatives | Typed-root handwritten JSON primitive; arbitrary descendants remain Any |

Canonical property order and whitespace are fixed. General strings use the value-preserving canonical convention in `primitives.md`; integers use an integer spelling. Format and Java-related annotations impose no extra assertions. The UUID's optional final LF is retained.

Upstream compilation passed. A tiny Qwen CPU fixture retained saved constraints while intersecting fixture choices; its minimal event with empty links parsed and validated against the original schema. `test_manual_lmql_group_a.GroupACpuTests.test_28_native_minimal_scaffold` reproduces it. The saved version now uses ordinary native Python SDK calls with full-prefix transport, avoiding a native inline-macro nesting failure. Deep optional combinations and arbitrary metric values still need targeted native execution probes before claiming audited faithful runtime coverage; compilation and the minimal fixture alone do not establish that coverage. No GPU run occurred.
