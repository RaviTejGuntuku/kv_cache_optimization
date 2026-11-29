# Single-choice intersection checkpoint

CPU-only evidence for deterministic common constraints applied to every branch
of one anyOf/oneOf. No GPU or serving-speed claim.

- `supplemental-summary.json`: compiler audit of all 25 unchanged supplemental
  schemas, explicit numeric profile and 8192-byte limit. 16 compile, up from 15.
  D13 (builder progress) is newly accepted. Four target-success schemas remain
  rejected/unimplemented; five expected rejection codes match. D24 still compiles
  despite its historical rejection expectation, which is retained in the audit.
- `full-regression.log`: full Python regression suite: **288 tests passed in 113.095 s**, including independent
  validator checks of original D13, exhaustive finite alternatives, object scope,
  oneOf exclusivity, and continued rejection of multiple choice systems.
- `pre-policy-test-update.log` preserves the initial run with three stale
  rejection expectations. Those tests now enumerate/check the supported valid
  alternatives. `interrupted-policy-update.log` is an intentionally stopped rerun
  while those expectations were being updated; it is not passing evidence.
- `focused-regression.log`: all 26 tests in the affected existing modules pass.
- OCaml tests: `opam exec --switch=default -- dune runtest --root implementation`.

The completed frozen v25 GPU runs predate these changes. This change does not
modify the 24-task primary development suite or its baseline comparisons.
