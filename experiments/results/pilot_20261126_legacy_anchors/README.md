# Draft-07 named-anchor checkpoint

CPU-only evidence; artifact version remains v26.

- `full-regression.log`: **308 tests passed**.
- `final-focused.log`: **20 reference/dialect tests passed** after adding the
  final identifier-type check for ignored `$id` siblings.
- `supplemental-summary.json`: latest 25-schema audit; **17 compiled**.
- `d12-diagnostic.json`: unchanged original D12 now has a precise
  UNSUPPORTED_DIALECT diagnostic for its undefined Draft-07 identifier fragment.
  It remains rejected and remains in the target corpus.
- OCaml unit tests ran with dune runtest.

No GPU session was started. The separate session-approval request remains pending.
See `docs/draft7_named_identifiers.md` for supported semantics and limitations.
