# KV cache literature pruning and falsifiable headroom studies

Research cutoff: November 1, 2026 (America/Chicago). Status: complete as a bounded pruning review; novelty is conditional, not universally certified.

## Read these first

- [Literature pruning and recommendation](literature_pruning_and_recommendation.pdf): decision, existing results, distributed settings, rejected proposals, and 45-source evidence ledger.
- [H1: parser return and causal reuse](studies/H1_parser_return_causal_reuse.pdf): a narrow conditional candidate beyond existing structural retention and dynamic rescoring.
- [H2: masks and delayed semantic damage](studies/H2_mask_slack_delayed_semantic_damage.pdf): a controlled test of compression tolerance rather than syntax validity.
- [D0: Oracle attribution](studies/D0_oracle_gap_attribution.pdf): prerequisite diagnostic, explicitly not a novelty claim.

The generic JIT and distributed-controller questions are rejected at their present scope. Neither H1 nor H2 is demonstrated headroom. No directly matched causal experiment was found in the checked corpus, but close prior art and incomplete coverage prevent an unconditional claim that they are genuinely unexplored.

## Reproducibility and evidence

- `sources/evidence_ledger.csv`: primary URLs, inspection depth and pruning implications. Abstract-only, implementation-documentation and unreviewed evidence are labeled.
- `rejection_ledger.csv`: rejected questions and reasons.
- `sources/search_log.json` and `sources/search_log_supplement.json`: search queries and tool results from this review; some entries overlap.
- `sources/retrieval_manifest.json`: retrieved full-text checksums. Full-text working copies remain local and are not included in the commit.
- `sources/local_evidence.csv`: local artifacts and their evidentiary roles.
- `existing_data_audit.json`: newly computed CPU-only Oracle and grammar-mask screens.
- `studies/protocols.json`: machine-readable H1/H2 specifications.
- `audit_existing_data.py`: regenerate the local-data audit using NumPy; reads existing results only.
- `research_content.py` and `build_reports.py`: regenerate reports using ReportLab.
- `verification.json`: PDF inspection and artifact checks.

The matched Oracle data located is September 30, not mid-October. The CPU mask audit uses already-synced October 20 data; it does not execute a model. Thresholds in the protocols are proposed project gates. A 100-task pilot cannot certify a 1-percentage-point quality margin; inconclusive uncertainty must remain inconclusive.

## Scope and success criteria

The rejected starting question combines transfer, capacity and admission under distributed load. This investigation must prune that broad space rather than repackage it. Cover exact prefix reuse, non-prefix/approximate reuse, retention, restore/recompute, memory tiers, representation, distributed execution, agents and application information, correctness/isolation, and evaluation methodology.

1. Build a primary-source evidence ledger and search log, including the user's local literature and September 30 matched SGLang/Oracle results. Verify influential claims in full text or official implementation documentation. Record when only an abstract is available.
2. Maintain an explicit rejection ledger. Existing solutions, renamed variants, combinations without a distinct mechanism, and untestable proposals are not survivors.
3. Adversarially search each surviving empirical question, specify its closest work, and state the precise unresolved measurement. A negative search is bounded evidence, not proof of universal novelty.
4. Produce a literature-pruning PDF and individual study PDFs only for defensible survivors. Each needs a counterfactual, causal estimand, feasible inputs, confound controls, numerical kill rule, and a smallest useful falsification step. Label feasibility limits and evidence gaps.
5. Render every PDF, inspect all pages, audit citations and thresholds, and commit only this directory in coherent checkpoints.

## Execution boundary

No GPU execution, remote job submission, instance provisioning, model inference, or GPU-dependent experiment is authorized. Local literature retrieval, text processing, analysis of already-synced artifacts, and PDF rendering are permitted. Proposed future experiments are specifications, not executed results.

## Novelty language

Use: covered / narrow unresolved empirical question / unresolved prior-art risk / rejected. Do not claim that a question is genuinely unexplored solely because a search found no exact title. If an apparent survivor is covered, remove it rather than pad the list.

## Local evidence anchors

- `../KV Cache Research/Lit Review/` and `../KV Cache Research/Key Questions.md` (relative to the repository root's parent).
- `../KV Cache Management Headroom Studies.docx`.
- `studies/results/runpod-paired-main-20260930T1448Z_analysis/point_summary.csv` and `validation.json`.
- `experiments/specs/sglang_strata_asap_prefetch/EXPERIMENT.md`.
- `design_jit.md`.

No files outside this research directory are to be edited.
