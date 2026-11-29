# Type-separated nested choices checkpoint

CPU-only compiler/runtime conformance evidence. Artifact v26 uses existing union
and presence instructions; no native instruction was added.

- `focused-regression.log`: 15 focused tests passed, including the unchanged
  original D14 license definition inside a test wrapper.
- `full-regression.log`: all 315 Python regression tests passed in 143.661 seconds.
  The OCaml build and test suite also passed.
- `supplemental-summary.json`: all 25 unchanged supplemental schemas, with the
  explicit numeric profile and 8192-byte limit. D14 remains blocked by its
  Draft-04 integer type assertion; compiler acceptance remains 17/25.

The preceding format-annotation change is included in the full suite. Its
focused evidence is in `pilot_20261126_format_annotations`. No GPU session has
been started; the approval request is still pending.
