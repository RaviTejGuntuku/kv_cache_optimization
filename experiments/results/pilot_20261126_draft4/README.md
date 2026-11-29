# Draft-04 compiler checkpoint

Local CPU validation only. No new GPU or serving-performance claim.

- `supplemental-summary.json`: all 25 unchanged schemas from
  `docs/development_suite/manifest.json`, with an 8192-byte generation limit and
  explicit decimal profile. 15 compile (previous checkpoint: 14); five intended
  successes remain unimplemented/rejected and five expected rejection codes match.
  D24 compiles despite its historical rejection expectation, as before.
- `full-regression.log`: complete Python implementation regression suite on the
  final compiler build: **284 tests passed**. Includes original D15 GeoJSON acceptance/rejection probes
  checked independently with Draft4Validator and preservation of source_schema.
- OCaml unit tests were also run with `dune runtest`.

The new adapter is documented in `docs/draft4_compatibility.md`. GPU results in
`pilot_20261126_v25_persistent` predate this change and remain frozen.
