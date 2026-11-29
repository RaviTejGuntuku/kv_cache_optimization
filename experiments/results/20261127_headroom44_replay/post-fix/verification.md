# Three-case post-fix verification

Original primary results remain unchanged. Same prompts, models, seeds, budgets, compiler and document runtime; patched mask-server only.

| Model | Task | Outcome | Seconds | Answer tokens |
|---|---|---|---:|---:|
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-10 | deadline | 600.7 | 2641 |
| mistralai/Mistral-7B-Instruct-v0.3 | benchmark-stress-10 | valid | 61.8 | 619 |
| mistralai/Mistral-Small-24B-Instruct-2501 | benchmark-stress-26 | deadline | 600.1 | 2358 |

Completed: 3/3. Successful outputs independently validated against the effective schema.
