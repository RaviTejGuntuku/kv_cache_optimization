# v26 nonfinite matching-array checkpoint

CPU correctness evidence for the typed Partitioned_array plan and native C++
executor. Original corpus schemas are unchanged.

- `full-regression.log`: initial complete run, 302 tests passed.
- `final-full-regression.log`: final complete run, **303 tests passed** after
  fixing unsupported-numeric-predicate classification and base-regex handoff
  metadata. `final-focused.log` and `exclusion-handoff-regression.log` preserve
  focused checks of those adjustments.
- `sanitizer-build.log`, `sanitizer-regression.log`: AddressSanitizer and
  UndefinedBehaviorSanitizer build and focused partitioned-array/runtime-session
  tests (**10 passed**).
- `supplemental-summary.json`: compiler audit of all 25 supplemental schemas with
  explicit decimal limits and 8192 output bytes. 17 compile (previously 16).
  D19 is newly accepted; three target successes remain blocked. Five designated
  rejection codes match. D24 retains its historical rejection expectation in
  the audit despite compiling, as in preceding checkpoints.

OCaml unit tests also ran with dune runtest. Details and limitations are in
`docs/nonfinite_matching_arrays.md`. Frozen v25 GPU runs predate this change;
this is not a model or serving-performance comparison.
