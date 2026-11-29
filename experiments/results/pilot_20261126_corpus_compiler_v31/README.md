# Whole-schema compiler pilot (v31 baseline)

The real compiler accepted 22/25 unchanged cached schemas selected deterministically by lowest schema hash among the earlier structural screen's candidates (four per suite, all five ExtractBench candidates). This is a compilation pilot, not a representative coverage estimate or generation result.

| Suite | Compiled | Explicit rejection |
|---|---:|---|
| ExtractBench | 5/5 | — |
| JSONSchemaBench-test | 4/4 | — |
| SchemaBench-Complex-subset | 4/4 | — |
| SchemaBench-Escape-local | 2/4 | Internal regex anchors; Draft-04 identifier compatibility |
| Benchson | 3/4 | Draft-04 identifier compatibility |
| mdonigian | 4/4 | — |

`metadata.json` records the compiler hash, selection, numeric profile and source commit; `results.jsonl` records source identities/hashes, exact errors and response hashes. Identify cases by suite, ID **and schema hash**: IDs alone can repeat across cached source files. The compiler is invoked with 8,192 output bytes and the declared 16-significant-digit numeric profile, orders −12 through 12. There is no compiler timeout, schema rewrite or model call.

The original structural screen is not evidence that construction is implemented. The three explicit failures expose this distinction. Compiled schemas still require independent runtime conformance and model completion testing. Timings are local diagnostics, not serving-performance comparisons.

Reproduce from the repository root with `python -m implementation.audit_corpus_compilation --output NEW_DIRECTORY` using the project virtual environment and a built compiler. Existing output directories are rejected to retain evidence.
