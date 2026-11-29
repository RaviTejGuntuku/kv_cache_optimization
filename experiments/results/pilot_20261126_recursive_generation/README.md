# Bounded recursive generation checkpoint

CPU conformance evidence for shared, depth-specialized static-reference procedures.
Artifact v27 records the request's `max_recursive_calls` (default 128). No GPU
comparison is claimed.

- `full-regression.log`: preliminary 334-test development run; compilation changes
  continued during this run. Use the final run as the authoritative full checkpoint.
- `final-full-regression.log`: intermediate 338-test run before the final graph
  composition-policy checkpoint.
- `verified-full-regression.log`: all 339 tests passed in 152.448 seconds on the
  final implementation, including workbench limit propagation.
- `final-focused-regression.log`: nine recursive tests, including 100-level chains,
  all small binary-tree alternatives, original D17, and exact byte boundaries.
- `sanitizer-regression.log`: earlier ten native sanitizer tests.
- `final-sanitizer-regression.log`: intermediate 13-test sanitizer run.
- `verified-sanitizer-regression.log`: all 14 tests passed in 8.544 seconds.
- `final-format-regression.log`: ten focused tests and OCaml checks pass after
  formatting only the newly added lowering cases; no logic changed.
- `graph-focused-regression.log`: ten focused recursive tests, including a
  30-schema branching cycle with shared policy checks and procedure bodies.
- `supplemental-summary.json`: unchanged 25-schema compiler audit with explicit
  numeric/byte/recursive limits: 18 compile, seven return explicit errors. D17
  is now accepted.
- `d17-cpu-probes.json`: authored nested installation-report fixture on D17's
  original schema. Valid output is reached in 24 holes; the invalid fixture is
  unreachable (fixture steering fails at its missing required field). This is
  not model inference, and the steering failure is not labeled a native decoder
  error.

The supplementary GPU manifest now has four original schemas with authored
requests, for 28 tasks including the unchanged primary 24. Historical v26 CPU
probes for the preceding three supplementary tasks are retained unchanged.
