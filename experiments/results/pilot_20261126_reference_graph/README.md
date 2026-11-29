# Static reference graph checkpoint

CPU-only compiler foundation for bounded recursive procedures. Recursive
construction remains unsupported; no new generation coverage is claimed.

- OCaml graph unit tests pass: mutual and same-instance cycles, mixed cycles,
  shared anchor/pointer targets, opaque payloads, dialect behavior, and a compact
  91-node branching graph. Build and all OCaml tests pass.
- `focused-regression.log`: initial 28-test run exposed legacy tuple traversal
  incorrectly producing INVALID_SCHEMA. The graph now traverses legacy tuple
  items and preserves the later unsupported-dialect result.
- `recursive-diagnostics.log`: three diagnostic tests pass, including original D17.
- `full-regression.log`: all 324 Python tests passed in 146.104 seconds.
- `final-focused-regression.log`: 31 tests passed in 14.478 seconds after the final
  resolver-record refactor; the OCaml suite was rerun successfully as well.

No artifact-version or native runtime change. No GPU session started. No claim
that child-instance progress establishes satisfiability, or that this graph pass
eliminates repeated work in the existing nonrecursive expansion/lowering passes.
