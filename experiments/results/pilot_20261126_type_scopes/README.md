# Type-specific scope checkpoint

CPU-only validation. `full-regression.log` records the Python implementation
suite: **293 tests passed**, including independent validator comparisons for schemas with missing or
union types. OCaml unit tests were also run using `dune runtest`.

`stac-compile.json` records the remaining explicit compiler failure for original
D19 after resolving its earlier missing-type failure. The nonfinite matching
array constructor remains pending. This is progress on an implementation
prerequisite, not a completed D19 generation or an increase in corpus acceptance.
The completed GPU runs predate this change.
