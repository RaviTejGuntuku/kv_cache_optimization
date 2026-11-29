# Active scope: JSON Schema Draft 2020-12 only

2026-11-26 user decision: defer other JSON Schema dialects. This supersedes the
legacy-adapter and unversioned-common-profile implementation obligations in older
design documents. No further legacy compatibility work is required for the MVP.
Existing compatibility code and historical results are not evidence for the new
active suite, and are not being deleted or rewritten.

## Corpus impact

The saved corpus contains **5,223 schema rows**. The new active partition contains
**2,391 rows (45.8%)**, representing **2,289 distinct schema content hashes**.
The remaining **2,832 rows (54.2%)** are archived, with their original schemas,
benchmark IDs, source locators and content hashes intact.

| Cached benchmark partition | Before | Retained | Archived | Retained share |
|---|---:|---:|---:|---:|
| BenchSon | 150 | 60 | 90 | 40.0% |
| mdonigian | 500 | 500 | 0 | 100.0% |
| ExtractBench | 5 | 5 | 0 | 100.0% |
| JSONSchemaBench test | 2,855 | 1,382 | 1,473 | 48.4% |
| SchemaBench Complex cached subset | 888 | 229 | 659 | 25.8% |
| SchemaBench Escape local | 825 | 215 | 610 | 26.1% |
| **Total** | **5,223** | **2,391** | **2,832** | **45.8%** |

These are schema rows, not semantic task counts or the entirety of each upstream
benchmark. Complex includes 888 of the previously identified 936 schemas; Escape
uses `model_schema` entries; SchemaBench Custom is absent from this cached corpus.

## Exact selection rule

- Retain **162 explicitly versioned 2020-12 schemas**, accepting official HTTP/HTTPS
  aliases and an empty trailing fragment.
- Retain **2,229 undeclared schemas under the existing application default of
  2020-12**. This is an explicit evaluation configuration, not a claim about the
  author's intended dialect. Do not infer a legacy version from syntax.
- Archive **2,707 explicitly older-draft schemas**, **90 unversioned declarations**,
  **20 custom/unrecognized declarations**, and **15 otherwise-retainable schemas
  with foreign declarations in schema-valued descendants**.
- Inspect schema locations, including definitions and local pointer targets;
  `$schema` inside instance-valued `const`, `enum`, examples or defaults is data.
  Conservatively archive mixed declared dialects even in definitions that might
  be unused. No schemas are rewritten or relabeled.

If we later require an explicit 2020-12 declaration, only **162** cases remain.
The present active suite deliberately retains the application-default cases.

## Effect on the previous feature screen

| Historical screen disposition | Before | Retained | Archived |
|---|---:|---:|---:|
| Feature candidate | 4,292 | 2,179 | 2,113 |
| Construction certificate required | 141 | 29 | 112 |
| Outside selected feature profile | 644 | 173 | 471 |
| Missing/reference dependency error | 33 | 8 | 25 |
| Invalid schema | 3 | 2 | 1 |
| Unrecognized dialect | 110 | 0 | 110 |

The historical candidate fraction changes from **82.2% to 91.1%** because the
denominator changed. **This is not improved compiler coverage.** The audit does
not run the compiler, generate instances, test satisfiability, or measure model
success. The two invalid schemas remain available as failure cases; 2,389 active
rows passed the earlier metaschema-structure check.

## Do difficult features remain?

Yes, although some now have very little representation. Counts below mean at
least one occurrence in a schema-valued location, not feature eligibility or
feasibility. Keywords can co-occur, and `uniqueItems` may explicitly be false.

| Keyword | Retained schemas | Archived schemas |
|---|---:|---:|
| `oneOf` | 254 | 498 |
| `anyOf` | 115 | 455 |
| `allOf` | 64 | 272 |
| `if` | 116 | 60 |
| `uniqueItems` | 97 | 207 |
| `patternProperties` | 61 | 319 |
| `propertyNames` | 12 | 41 |
| `contains` | 4 | 9 |
| `dependentRequired` | 2 | 1 |
| `unevaluatedProperties` | 7 | 1 |
| `unevaluatedItems` | 2 | 1 |
| `$ref` | 497 | 1,036 |

The retained suite still exercises choices, conditionals and uniqueness. It has
weak natural coverage for matching counts and dependency/closure rules, so retain
separately labeled authored contract tests for those features. Seventeen retained
schemas contain legacy `dependencies`; this keyword does not acquire legacy
assertion semantics under the 2020-12 default. Dialect inclusion is not compiler
acceptance, and no adapter-based claim should be made for those cases.

## Artifacts and verification

- [Machine-readable summary](../experiments/results/20261126_draft202012_scope/summary.json)
- [All-row dispositions](../experiments/results/20261126_draft202012_scope/manifest.jsonl)
- [Active manifest](../experiments/results/20261126_draft202012_scope/active_manifest.jsonl)
- [Scoped historical support profile](draft202012_support_profile.json)
- [Archive and restoration notes](../archive/schema-dialects/20261126/README.md)

The shared corpus loader now returns the active partition by default. Historical
audits can request `schemas(include_archived=True)`. The compiler corpus pilot
uses the scoped profile, so it cannot accidentally select archived candidates.
Original benchmark caches and historical reports remain untouched.

Verification: every loaded schema matched its existing SHA-256; archived payloads
were read back and rehashed; active and archived identities form a disjoint,
lossless partition of all 5,223 rows. Six focused selection tests cover default
semantics, aliases, nested declarations, malformed/unknown URIs, annotation data,
pointer targets and cycles. This is a dialect-selection audit, not a new GPU run.
