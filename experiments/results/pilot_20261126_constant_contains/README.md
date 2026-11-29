# Constant contains CPU checkpoint

Typed normalization converts constant matching predicates into ordinary array
length constraints. No native runtime changes or new GPU results are claimed.

- `full-regression.log`: all 355 tests pass in 169.660 seconds.
- `sanitizer-regression.log`: all seven matching-array tests pass against the sanitized runtime
  in 55.902 seconds.
- OCaml tests: `opam exec --switch=default -- dune runtest --root implementation`.

The seven focused tests include exhaustive small finite domains and budget checks,
nonfinite item probes, uniqueness, tuples, annotations, and non-array alternatives.
