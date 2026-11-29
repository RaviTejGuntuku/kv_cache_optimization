# Draft-04 integer spelling checkpoint

CPU-only conformance evidence. Positive legacy integer fields/items use a typed
AOT digits-only numeric language; modern numeric semantics are unchanged. No
runtime instruction or artifact-version change is needed.

- `focused-regression.log`: 11 legacy-adapter tests pass.
- `final-focused-regression.log`: eight integer-specific tests pass, including
  the added native token-mask test, complete small profile domains, byte limits,
  unique numeric/record arrays, and explicit rejection of unsupported lexical
  interactions through references.
- `full-regression.log`: all 346 tests passed in 151.166 seconds (before the
  added token-mask test). OCaml tests also pass.
- `supplemental-summary.json`: unchanged 25-schema audit remains 18 compiled
  and seven explicit errors; D14 now stops at the media-type pattern.

D14 advances past its original integer field but still fails at the media-type
regex. No whole-schema coverage increase or GPU result is claimed. The GPU
comparison remains pending the session approval already requested.
