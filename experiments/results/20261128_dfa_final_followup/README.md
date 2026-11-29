# Exact DFA and dense-emission followup

Final source commit: `57f5bdbb`, including prior DFA optimizations. The frozen binary, exact source schema hashes, numeric/execution profiles, output hashes, artifact sizes, and wall-clock measurements are retained in metadata.json and results.jsonl. Cases run sequentially: 1883, 1904, 2260, 2292. Results are appended on completion.

No schema size cap or semantic relaxation was introduced. Unicode predicates are partitioned exactly, canonical-wire composition avoids repeated NFAs, bounded residuals are interned during construction, full-row hashing avoids pathological collisions, and reverse graph edges are deduplicated. Emission retains immutable integer arrays densely and writes ordinary JSON arrays directly without an intermediate Yojson tree. ASCII-only regexes retain 128-column tables; Unicode tables retain 256 columns. Artifact format is unchanged, though ASCII alphabet preservation can change byte-level hashes relative to intermediate versions.

Validation: full OCaml suite and five independent finite-language integration tests pass. Regressions cover Unicode boundaries, overlapping classes, word boundaries, bounded word counts, exhaustive finite alphabets, repeated transition rows, exact number/string serialization, emitted transition equality, and ASCII/Unicode table widths.

Original frozen audit and GPU artifacts are unchanged. Operational interruptions of diagnosed pathological original compilations are separately recorded under the original audit's diagnostics/manual-interventions.jsonl; those are not schema rejection or configured timeout. These local timings include host/audit contention and are diagnostic results, not isolated paper performance measurements.

This cohort also omits the redundant second minimization of bounded wire DFAs whose complete residuals were already interned during construction.

## Completed results

| Case | Compiler outcome | Elapsed seconds | Artifact bytes |
|---|---|---:|---:|
| 1883 | Compiled | 1.10 | 275887 |
| 1904 | Compiled | 95.87 | 1002472424 |
| 2260 | Compiled | 53.15 | 1113466391 |
| 2292 | Compiled | 51.64 | 1113475154 |

All four returned exit 0 and emitted a compiled-artifact header. This is compilation evidence, not a new end-to-end generation/soundness sweep. Dense artifacts for the three GCloud cases are approximately 1 GB each; loading them into generic Python JSON trees can require much more memory. Compact serialized transition representations remain an optimization opportunity.
