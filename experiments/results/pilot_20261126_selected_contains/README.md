# Selected matching constraint handoff

Runtime requests now include `selected_contains_constraint` at the exact active value path. The prompt packet preserves it in domain restrictions. Matching branches use the predicate; nonmatching branches use its negation. This includes forced branches and finite-set predicates. It adds context rather than changing accepted languages, compiler plans or artifact version v30.

- `regression.log`: all 391 compiler/runtime tests pass (220.790s).
- `sanitized.log`: all three new handoff tests pass with the sanitized runtime (4.882s).
- `http-smoke.json`: the refreshed local workbench exposes the positive predicate at /0 and its negation at /1, then completes `["a","b"]`. Manual answers; no learned model/GPU was used.
- `identity.json`: source parent plus runtime and prompt-packet source hashes.

The tests check every prompt interface, forced nonmatching choices, escaped record-field paths, absence of leakage into payload fields, and finite value choices that must not be mistaken for partition choices. Schema coverage remains unchanged; no new benchmark/baseline or performance claim is made.
