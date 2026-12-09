# Rejections and semantic failures

These are different outcomes and must remain separate in the presentation.

| Outcome | Meaning | Frozen four-model result |
|---|---|---|
| SchemaMason compiler rejection | Schema is outside the supported independently constructible branch policy | M-eval-287, once per model: 4 cells |
| llguidance compiler rejection | Strict compilation rejects unsupported schema features | 108 cells: 27 per model |
| Context configuration rejection | Completion cannot be certified for the request's context/policy | New CPU check rejects all 8 historical overflow configurations before generation; original rows are retained |
| Semantic failure | A completed document misses, invents or misattributes facts, or violates the extraction instructions | SchemaMason: 80 completed documents fail semantic scoring |
| Incomplete execution | No complete document exists to score | SchemaMason: 8 context exhaustions + 1 deadline in the frozen run |

## Why the schemas were rejected

SchemaMason's M-eval-287 rejection is `Presence exclusions coupled to a controller are outside independent-branch policy`. Its optional-field presence constraints interact with the controller choice, so the current compiler cannot treat the branches as independently constructible under the agreed support rule. This is an intended structural rejection, not a judgment that the source text is semantically wrong or that JSON Schema itself is unsatisfiable.

For each model, strict llguidance compilation rejected 18 conditional schemas (11 if/then/else and 7 if/then), 6 uniqueItems schemas, and 3 oneOf schemas. These are limitations of the tested strict backend/configuration, not claims that every current implementation or alternative encoding lacks these features. We did not drop the constraints to make compilation succeed.

## Why semantically wrong outputs failed

Schema conformance alone cannot establish factual correctness. A document may have the right types, required keys and lengths while attaching a real fact to the wrong entity, inventing a missing measurement, copying schema descriptions as evidence, omitting requested source facts, or inserting unsupported details.

Examples from source review include Kubernetes list-level resourceVersion/self-link facts copied into individual records, invented measurements when none were reported, and identifiers padded with unrelated surrounding facts. Missing measurements are not zero. Source-supported paraphrases and permitted additions pass; unsupported claims do not.

The 55 previously review-only outputs were resolved as 34 pass and 21 fail. Nine passes are your explicit adjudication of the underspecified M-eval-462 field, applied across methods/models. They are recorded as user-approved overrides and do not indicate improved model generation. Another 75 already-failing outputs with review flags retain their prior failure scores; this was not a fresh exhaustive rescore of every output.

## Current numbers, all scheduled cells retained

| Method | Schema-valid | Semantic pass | Both |
|---|---:|---:|---:|
| SchemaMason | 227/240 (94.6%) | 147/240 (61.3%) | 147/240 (61.3%) |
| XGrammar | 211/240 (87.9%) | 143/240 (59.6%) | 143/240 (59.6%) |
| llguidance | 123/240 (51.3%) | 82/240 (34.2%) | 82/240 (34.2%) |
| Unconstrained | 222/240 (92.5%) | 180/240 (75.0%) | 179/240 (74.6%) |

SchemaMason's 240 cells comprise 147 semantic passes, 80 completed semantic failures, 4 compiler rejections and 9 incomplete executions. No schema-invalid completed SchemaMason document was observed in this run; that observation alone is not a universal completion proof.

All verdicts, source excerpts and provenance are in `Reviewed Verdicts.json` and on the website's semantic-review page. Original automated scores remain archived.
