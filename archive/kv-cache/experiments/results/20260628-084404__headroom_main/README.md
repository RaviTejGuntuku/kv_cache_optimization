# Headroom Main

This is the curated main headroom bundle.

It has three workload tracks:

- `prefix_exact_main`: exact prefix reuse only
- `mixed_reuse_main`: exact prefix + non-prefix + approximate reuse
- `rag_main`: RAG-heavy non-prefix reuse

Within each track:

- `oracle0/`: the main Oracle 0 rerun outputs and summaries
- `marginal_counterfactuals/`: one-object-at-a-time gain measurements
- `missed_opportunity_accounting/`: attribution of unrealized reusable value by cause
- `plots/`: the human-facing summary plots and coverage tables

Removed from the curated bundle:

- empty `nsys/` profiler directories

Kept because they are canonical:

- `run_manifest.json`
- `summary.json`
- measurement `.jsonl` files
