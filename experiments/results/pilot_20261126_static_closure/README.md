# Static local closure checkpoint

Compiler change: typed `unevaluatedProperties` / `unevaluatedItems` children and exact local normalization. No runtime/artifact change, GPU run, benchmark-manifest edit, or model prompt change.

- `policy-audit.json`: re-run of the unchanged 26 authored policy probes: 17 compile, 9 report unavailable construction (previously 15/11). Records binary SHA-256 and source parent plus changed files.
- `regression.log`: full compiler/runtime Python regression: 370 tests pass (197.758s).
- `regression-old-expectations.log`: initial run; two old assertions expected local closure to remain unsupported. Updated them to check finite-value enforcement and an actually unresolved composed scope.
- `primary-preflight.json` and `supplemental-preflight.json`: all 30 expected task dispositions and 91 native fixture probes pass (25 generation cases, 5 expected errors).
- `sanitized.log`: six closure regression tests against the sanitized native runtime; all pass (5.417s).
- OCaml `dune runtest` also passed.

The six closure tests check valid/invalid native reachability against `Draft202012Validator`, typed extra keys/tails, explicit existing additional/items constraints, pattern keys, required undeclared keys, other instance types, nested scopes and references. Annotation-dependent composed/contains cases remain explicit errors. These checks are finite empirical evidence, not a formal proof or complete policy certification.
