# SchemaMason adjudicated results

Adjudicated: 55 review-only outputs resolved (34 pass, 21 fail), including nine explicit user-approved M-eval-462 passes. Original automated scores archived; no model reruns.

All 60 scheduled tasks remain in each model/method denominator. Joint = schema-valid document AND semantic pass. Noncompletion and rejection remain failures to produce a joint-valid result.

| Model | Method | Schema valid | Semantic pass | Joint pass | Original semantic pass |
|---|---|---:|---:|---:|---:|
| qwen8b | SchemaMason | 59/60 | 45/60 | 45/60 | 42/60 |
| qwen8b | XGrammar | 49/60 | 32/60 | 32/60 | 31/60 |
| qwen8b | llguidance | 30/60 | 21/60 | 21/60 | 20/60 |
| qwen8b | Unconstrained | 57/60 | 44/60 | 44/60 | 41/60 |
| qwen14b | SchemaMason | 59/60 | 42/60 | 42/60 | 38/60 |
| qwen14b | XGrammar | 52/60 | 40/60 | 40/60 | 37/60 |
| qwen14b | llguidance | 29/60 | 25/60 | 25/60 | 22/60 |
| qwen14b | Unconstrained | 56/60 | 51/60 | 51/60 | 46/60 |
| mistral7b | SchemaMason | 50/60 | 26/60 | 26/60 | 26/60 |
| mistral7b | XGrammar | 55/60 | 37/60 | 37/60 | 34/60 |
| mistral7b | llguidance | 32/60 | 17/60 | 17/60 | 15/60 |
| mistral7b | Unconstrained | 51/60 | 39/60 | 38/60 | 37/60 |
| mistralnemo | SchemaMason | 59/60 | 34/60 | 34/60 | 30/60 |
| mistralnemo | XGrammar | 55/60 | 34/60 | 34/60 | 34/60 |
| mistralnemo | llguidance | 32/60 | 19/60 | 19/60 | 19/60 |
| mistralnemo | Unconstrained | 58/60 | 46/60 | 46/60 | 46/60 |

## Totals across four models

| Method | Schema valid | Semantic pass | Joint pass |
|---|---:|---:|---:|
| SchemaMason | 227/240 | 147/240 | 147/240 |
| XGrammar | 211/240 | 143/240 | 143/240 |
| llguidance | 123/240 | 82/240 | 82/240 |
| Unconstrained | 222/240 | 180/240 | 179/240 |

## Interpretation

No schema result, latency measurement, prompt or raw score changed. 75 already-failing outputs with additional review flags retain their existing failure verdicts. Unscored noncompleted requests are not unresolved semantic reviews. Updated paired joint-success timings are in summary.json; membership changes reflect adjudication, not faster execution.

The original automatic report is retained in [original-automatic/results.md](original-automatic/results.md). All individual judgments and user-override provenance are in [semantic-review.json](semantic-review.json).
