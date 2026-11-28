# MVP schemas after dialect and feature filtering

2026-11-26. Apply the existing selected-feature screen to the active Draft 2020-12
corpus. This is a partition of existing evidence, not a new compiler execution.

| Benchmark | Active rows | Feature candidates | Construction certificate required | Other exclusions/errors |
|---|---:|---:|---:|---:|
| BenchSon | 60 | 60 | 0 | 0 |
| mdonigian | 500 | 432 | 0 | 68 |
| ExtractBench | 5 | 5 | 0 | 0 |
| JSONSchemaBench test | 1,382 | 1,328 | 14 | 40 |
| SchemaBench Complex cached subset | 229 | 184 | 10 | 35 |
| SchemaBench Escape local | 215 | 170 | 5 | 40 |
| **Total** | **2,391** | **2,179** | **29** | **183** |

**Use 2,179 as the current feature-candidate working set.** The additional29 are
not promised successes: they need the existing AOT construction checks, including
bounded recursion, exact regular-language construction and reference/composition
analysis. This is implementation/verification work, not a request for new user
design decisions. The other183 comprise173 outside the selected feature profile,
8 dependency errors and2 invalid schemas. Keep invalid cases separately as
negative contract tests; do not count them as valid-generation opportunities.

The2,179 are91.1% of the active corpus and41.7% of the original5,223 rows.
Including all29 certificate cases would give2,208 (92.3% of active rows), but
that is conditional scope headroom, not measured compiler coverage.

The leading exclusion flags are overlapping/nonlocal `oneOf` constructions
(79 rows), conditionals beyond isolated-controller rules (67), general negation
(12), and open-object uniqueness (12). Flags overlap, so do not sum them.
The schema language and actual conformance contract determine acceptance;
syntax presence alone does not prove support. Format mode remains annotation
unless an explicit, implemented assertion profile is selected.

## Exact schema identities

- [2,179 feature candidates](mvp_feature_candidates.jsonl)
- [29 construction-certificate cases](mvp_certificate_cases.jsonl)
- [All active dispositions and reasons](draft202012_support_profile.json)

Each candidate record includes benchmark, ID, original schema SHA-256, source
locator, dialect disposition and the existing feature-screen result. Schema
contents remain in the original caches; the common loader supplies the active
partition. The dialect audit verifies source hashes and lossless partitioning.

Most active rows omit `$schema` and use the explicit application default2020-12;
they are not all explicitly labeled2020-12 by their authors. Other-draft schemas
with proven identical relevant semantics could be reused without adapters, but
there is no new cross-draft investigation in the MVP and no change to the counts
above. Backward compatibility is future work (design §24.3).
