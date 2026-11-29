# Finite string exclusion checkpoint

CPU-only evidence. `full-regression.log` records the complete Python regression
suite (**296 tests passed**). `focused-mask-regression.log` additionally reruns the four string-exclusion
tests after adding native token-mask assertions, including token-budget-dependent
prefix reachability. The compiler/runtime source did not change between these
runs. OCaml unit tests also pass (`dune runtest`).

The compiled exclusion domain uses the existing runtime DFA instruction. This
checkpoint does not claim support for general nonfinite matching arrays or
increase supplemental corpus compilation; D19 remains blocked by that constructor.
