# Shared procedure call checkpoint

Artifact v27 introduces checked procedure tables and calls. Existing supported
schemas emit empty tables; recursive schema lowering is still pending. No new
benchmark coverage or GPU completion claim is made.

- OCaml shared-plan tests verify dependency-ordered emission, body sharing,
  minimum costs, and metadata traversal on a 30-layer branching DAG.
- `full-regression.log`: all 328 tests passed in 151.325 seconds, including four native procedure
  tests for interactive/replay equivalence, budget reservation, malformed calls,
  and a 10,000-link alias chain.
- `sanitizer-build.log` / `sanitizer-regression.log`: native ASan/UBSan build and
  all nine procedure/session tests passed in 5.471 seconds (sanitizers enabled).

- `contract-reachability.json`: unchanged primary 24 tasks; 19 compile, five
  expected errors, all 77 instance probes agree with the independent validator.
  Binary identity was verified. This uses scripted responses, not a model.
- `final-focused-regression.log`: four native procedure tests pass after removing
  unrelated formatting changes in the lowering source; OCaml tests also pass.

GPU comparison remains pending session approval. The prepared primary and
supplemental tasks are unchanged; the next run must use matching v27 binaries.
