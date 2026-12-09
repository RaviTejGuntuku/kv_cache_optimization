# Preliminary SchemaMason results

Snapshot analyzed on the Mac around 2026-12-09 02:03 UTC. This table uses only tasks with records from all four methods; it is not the final 60-task denominator for unfinished models. Raw automatic scores are preserved without adjudication.

| Model | Matched tasks | SchemaMason joint pass | XGrammar | llguidance | Unconstrained |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 52 | 41 | 30 | 18 | 38 |
| Qwen3-14B | 56 | 38 | 35 | 19 | 43 |
| Mistral-7B | 52 | 26 | 33 | 14 | 34 |
| Mistral-Nemo | 60 | 30 | 34 | 19 | 46 |

Schema validity is strong, but factual accuracy gains are model-dependent. SchemaMason has 59/60 schema-valid Nemo completions, with 30 automatic joint passes, 24 semantic failures, five valid outputs needing source review, and one compiler rejection. Unresolved review cases are not confirmed factual failures. Review flags can also coexist with a confirmed failure elsewhere in the document.

The automatic Nemo failure reasons predominantly involve missing reference facts (33 issue flags), mismatched facts (nine), and collection cardinality (five). Counts are issue flags, not distinct tasks. They suggest investigating optional-field selection, nested facts, and exact identifier extraction; they do not establish a causal diagnosis.

On jointly successful paired attempts, median baseline/SchemaMason warm latency ratios were 0.747, 0.728, 0.948, and 0.611 for XGrammar on Qwen8B, Qwen14B, Mistral7B, and Nemo respectively. Ratios below one mean SchemaMason took longer. These are instrumented timings with different success subsets, not unconditional speedups.

Strict llguidance rejects 27 schemas per model. Qwen14B also records GPU memory exhaustion on three long-document tasks across whole-document baselines. Preserve both as outcomes, with no retries. These affect coverage and the subset used for successful-latency comparisons.

The final report will use all 60 scheduled tasks per model and arm, include status breakdowns and raw paths, and require checksum verification of every model's raw local copy.
