# SchemaMason results

All counts use 60 scheduled tasks per model and method. Semantic and joint passes are automatic revised60-facts-v1 verdicts; unresolved review cases are not counted as passes or silently converted into factual failures.

| Model | Method | Schema valid | Semantic pass | Joint pass | Needs review |
|---|---|---:|---:|---:|---:|
| mistralai/Mistral-7B-Instruct-v0.3 | SchemaMason | 50/60 | 26/60 | 26/60 | 5 |
| mistralai/Mistral-7B-Instruct-v0.3 | XGrammar | 55/60 | 34/60 | 34/60 | 5 |
| mistralai/Mistral-7B-Instruct-v0.3 | LLGuidance | 32/60 | 15/60 | 15/60 | 2 |
| mistralai/Mistral-7B-Instruct-v0.3 | Vanilla | 51/60 | 37/60 | 36/60 | 5 |
| mistralai/Mistral-Nemo-Instruct-2407 | SchemaMason | 59/60 | 30/60 | 30/60 | 5 |
| mistralai/Mistral-Nemo-Instruct-2407 | XGrammar | 55/60 | 34/60 | 34/60 | 2 |
| mistralai/Mistral-Nemo-Instruct-2407 | LLGuidance | 32/60 | 19/60 | 19/60 | 0 |
| mistralai/Mistral-Nemo-Instruct-2407 | Vanilla | 58/60 | 46/60 | 46/60 | 2 |
| Qwen/Qwen3-14B | SchemaMason | 59/60 | 38/60 | 38/60 | 4 |
| Qwen/Qwen3-14B | XGrammar | 52/60 | 37/60 | 37/60 | 4 |
| Qwen/Qwen3-14B | LLGuidance | 29/60 | 22/60 | 22/60 | 4 |
| Qwen/Qwen3-14B | Vanilla | 56/60 | 46/60 | 46/60 | 6 |
| Qwen/Qwen3-8B | SchemaMason | 59/60 | 42/60 | 42/60 | 4 |
| Qwen/Qwen3-8B | XGrammar | 49/60 | 31/60 | 31/60 | 1 |
| Qwen/Qwen3-8B | LLGuidance | 30/60 | 20/60 | 20/60 | 1 |
| Qwen/Qwen3-8B | Vanilla | 57/60 | 41/60 | 41/60 | 5 |

## Paired successful latency

Instrumented warm window: immediately before per-request compilation/preparation through response fulfillment, including final serialization. Each comparison includes only tasks where both methods jointly passed. Baseline/SchemaMason ratios below one mean SchemaMason took longer. Different pairs have different success subsets.

| Model | Baseline | Paired successes | Median baseline/SchemaMason seconds ratio |
|---|---|---:|---:|
| mistralai/Mistral-7B-Instruct-v0.3 | xgrammar_any_order | 20 | 0.948 |
| mistralai/Mistral-7B-Instruct-v0.3 | llguidance | 8 | 0.885 |
| mistralai/Mistral-7B-Instruct-v0.3 | unconstrained | 21 | 0.961 |
| mistralai/Mistral-Nemo-Instruct-2407 | xgrammar_any_order | 23 | 0.611 |
| mistralai/Mistral-Nemo-Instruct-2407 | llguidance | 10 | 0.627 |
| mistralai/Mistral-Nemo-Instruct-2407 | unconstrained | 29 | 0.643 |
| Qwen/Qwen3-14B | xgrammar_any_order | 29 | 0.728 |
| Qwen/Qwen3-14B | llguidance | 16 | 0.587 |
| Qwen/Qwen3-14B | unconstrained | 35 | 0.564 |
| Qwen/Qwen3-8B | xgrammar_any_order | 26 | 0.747 |
| Qwen/Qwen3-8B | llguidance | 13 | 0.618 |
| Qwen/Qwen3-8B | unconstrained | 34 | 0.517 |

## Recorded outcomes

- mistralai/Mistral-7B-Instruct-v0.3 / ours: valid_completion=50, context_exhaustion=8, compiler_rejection=1, generation_deadline=1
- mistralai/Mistral-7B-Instruct-v0.3 / xgrammar_any_order: generation_deadline=1, valid_completion=55, schema_invalid=4
- mistralai/Mistral-7B-Instruct-v0.3 / llguidance: valid_completion=32, compiler_rejection=27, generation_deadline=1
- mistralai/Mistral-7B-Instruct-v0.3 / unconstrained: valid_completion=51, schema_invalid=6, invalid_json=3
- mistralai/Mistral-Nemo-Instruct-2407 / ours: valid_completion=59, compiler_rejection=1
- mistralai/Mistral-Nemo-Instruct-2407 / xgrammar_any_order: valid_completion=55, schema_invalid=4, generation_deadline=1
- mistralai/Mistral-Nemo-Instruct-2407 / llguidance: valid_completion=32, compiler_rejection=27, generation_deadline=1
- mistralai/Mistral-Nemo-Instruct-2407 / unconstrained: valid_completion=58, invalid_json=2
- Qwen/Qwen3-14B / ours: valid_completion=59, compiler_rejection=1
- Qwen/Qwen3-14B / xgrammar_any_order: valid_completion=52, schema_invalid=4, runtime_failure=3, generation_deadline=1
- Qwen/Qwen3-14B / llguidance: valid_completion=29, compiler_rejection=27, runtime_failure=3, generation_deadline=1
- Qwen/Qwen3-14B / unconstrained: valid_completion=56, schema_invalid=1, runtime_failure=3
- Qwen/Qwen3-8B / ours: valid_completion=59, compiler_rejection=1
- Qwen/Qwen3-8B / xgrammar_any_order: valid_completion=49, invalid_json=2, schema_invalid=8, generation_deadline=1
- Qwen/Qwen3-8B / llguidance: valid_completion=30, compiler_rejection=27, generation_deadline=3
- Qwen/Qwen3-8B / unconstrained: valid_completion=57, schema_invalid=2, invalid_json=1

## Verification and interpretation

- Independently revalidated schema verdicts: 960/960 agree with recorded verdicts.
- Trace audit: 6529 calls, 179216 output positions, 504 baseline prompt-pair comparisons; 0 issues. See summary.json for details.
- Every included model requires a passing local SHA-256 verification record before this report runs.
- Compiler rejection, generation deadlines, context exhaustion, and GPU memory errors remain outcomes. No scheduled cell was retried.
- The Mistral-7B tokenizer forced-span fix was deployed before its scheduled cells; other models retain their earlier frozen source. Per-model source hashes preserve this difference.
- Trace-overhead smoke probes use the same short synthetic prompt and GPU events on both sides; they do not estimate all instrumentation overhead on long workloads.
- Constructor-serialized document tokens and model answers are separate representations; their counts must not be added as if they were one generated stream.
- Detailed warm/cold timing, token work, mask-pressure aggregates, and pairwise joint-pass differences are in summary.json; per-cell values and exact raw paths are in scheduled-cells.csv.
- Cold window: artifact ready and fresh document KV through response fulfillment. CPU/GPU substage durations can overlap and must not be summed into wall totals.
