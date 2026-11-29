# Schema-preserving compilation audit corpus

This is a materialized, schema-only subset of the existing active Draft 2020-12
support inventory. It contains **2,386 schemas**, not newly authored tasks.
Every schema's canonical JSON hash matches `docs/draft202012_support_profile.json`.
No schema, dialect declaration, or constraint was rewritten.

| Source | Schemas |
|---|---:|
| Benchson | 60 |
| mdonigian | 500 |
| JSONSchemaBench test splits | 1,382 |
| SchemaBench complex subset | 229 |
| SchemaBench Escape local | 215 |

The source inventory has 2,391 active rows. Five ExtractBench schema caches were
missing and are explicitly listed in `inventory.json`; they are **source
exclusions**, not compiler rejections. This selection does not depend on any
compiler outcome. Schema identities are benchmark/id/hash, so identical schemas
appearing in different benchmarks remain separate inventory rows. Do not claim
2,386 distinct schema languages.

## Recovery and provenance

The original temporary Benchson and mdonigian caches no longer existed. All 60
Benchson schema hashes were found exactly in the pinned JSONSchemaBench parquet
cache, restoring the schema without recreating its prompt. The mdonigian corpus
was available in `/tmp/paper-task-additions/mdonigian.jsonl`; all 500 selected
schema hashes match the frozen inventory. Each materialized record retains the
old locator, actual recovery source and recovery method.

`tasks.jsonl` is self-contained for schema compilation. Rebuilding it additionally
requires the cached sources named in `implementation/materialize_schema_audit.py`:

```sh
.venv-structured-gen/bin/python -m implementation.materialize_schema_audit
```

## Independent expectation screen

The saved support inventory supplies the `expected_status`, reasons, and
construction-certificate requirements. It does not use the new compiler's results.

- 2,174 `feature_candidate`
- 173 `outside_initial_profile`
- 29 `construction_certificate_required`
- 8 `dependency_error`
- 2 `invalid_schema`

A feature candidate is **not** an independent satisfiability proof or unconditional
promise of successful compilation. Differences require triage against structural
policy, schema validity, source dependencies and actual construction behavior.
Do not automatically rewrite expectations to agree with the compiler, and do not
weaken the schema to turn a mismatch into acceptance.

This is compilation-only input. It contains no extraction prompts and establishes
neither semantic accuracy nor runtime enforcement.
