# Reference sibling intersections

CPU-only conformance checkpoint; artifact v26 and native runtime are unchanged.

- `focused-regression.log`: six focused tests pass, including native acceptance
  versus independent dialect validation and preservation of closed-object scopes.
- `full-regression.log`: initial 320-test run found two obsolete expectations of
  blanket sibling rejection. Both were replaced with dialect-correct assertions;
  the initial failure evidence is retained.
- `final-full-regression.log`: all 321 tests passed in 146.855 seconds after
  those updates, including the additional closed-object scope test.
- `supplemental-summary.json`: unchanged 25-schema audit remains 17 compiled and
  eight explicit errors. This is compilation, not a GPU completion result.

The OCaml build and unit tests passed. No GPU session was started. This does not
close recursive-reference support or claim superiority over any baseline.
