# Pattern-search correctness checkpoint

This checkpoint implements unanchored and one-sided-anchored regular-expression
search by AOT DFA construction. Native runtime opcodes are unchanged.

- `full-regression.log`: all 352 CPU tests pass in 167.440 seconds.
- `sanitizer-regression.log`: 14 regex tests pass against the rebuilt sanitized
  native runtime and mask server (10.301 seconds).
- OCaml tests pass with `opam exec --switch=default -- dune runtest --root implementation`.

The ECMAScript oracle checks 13 search/anchor patterns against 18 strings, both
without a maximum length and with maxLength=2. Native generation additionally
checks accepted and rejected responses. Existing Unicode, malformed-byte,
mask-budget, exclusion and corpus tests are retained. No new GPU result is claimed.
