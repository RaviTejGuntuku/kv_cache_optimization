# Semantic failure appendix examples

Added three native appendix slides to CS 378H: Independent Research Presentation:
- semantic_appendix_ours: Mistral-7B-Instruct-v0.3 / SchemaMason / T06 — invented temperature and humidity.
- semantic_appendix_xgrammar: Mistral-7B-Instruct-v0.3 / XGrammar 0.2.8 / M-eval-176 — schema declarations copied into the instance.
- semantic_appendix_unconstrained: Mistral-Nemo-Instruct-2407 / unconstrained Transformers / B-kb_97_Normalized — list resourceVersion assigned to a member.

All three were schema-valid completions and failed adjudicated semantic review. These are selected illustrative examples, not a representative sample. They come from the historical full experiment, not the later token-policy implementation. No raw scores were changed.

Each slide uses native editable source text and actual output excerpts, model/task, schema/semantic outcome, BF16, greedy, seed 0, strict determinism, reasoning off, one attempt, L40S, and method-specific settings. Full model revisions, manifest source revision, template hash, original source, output, adjudication and local raw paths are in examples.json and slide speaker notes. Shared software versions were verified in synced pip-freeze.txt: torch 2.9.0+cu128, transformers 4.57.1, xgrammar 0.2.8. Generation cap 300 seconds.

Existing native appendix exemplar nov12_validity was duplicated; all eight content objects replaced, source/output frames retained. Native slide thumbnails inspected for each new slide; original slides retained.
