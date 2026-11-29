# Optimized pilot correctness comparison

Run after syncing raw GPU records to this Mac:

```sh
.venv-structured-gen/bin/python -m experiments.analysis.optimization_semantic_report \
  experiments/results/NEW_SYNCED_PILOT \
  --out experiments/results/NEW_SYNCED_PILOT/report
```

The derived `comparison.json`, `summary.json`, and `tasks/<id>.json` live in the explicitly derived `report/` child or a separate analysis directory. Task payloads contain schema, source, reference, and current/historical records with raw outputs, prompts and mask diagnostics. The report never writes raw scores or reads historical timing fields.

## Comparison contract

- Historical source: `experiments/results/20261129_targeted60_l40s`.
- Primary historical cell: **repetition 2 / resident**, the previously inspected source-audit cohort. All six historical cells were already exposed; this is not a fresh held-out evaluation. All six remain visible as per-task sensitivity counts, without selecting the best result.
- New source: `implementation.optimization_pilot` manifest and `evaluations/*.json`. New executions use the selected interface recorded by the pilot. Cold versus resident compilation is not a semantic matching criterion; there is **no paired timing claim**.
- Require exact task-manifest bytes, model identifier and model revision, reasoning off, task ID, and (where included) schema and input content. Rows without schema/input, such as compilation rejection records, inherit identity from their manifest. Unexpected or duplicate cells stop analysis.
- Re-score all parseable outputs using the same current frozen semantic rubric. Preserve the independently supplied schema-conformance outcome. A schema-invalid document may be semantically correct.
- Human decisions transfer only for the exact task, system, and output hash. Superseded judgments do not apply. Conflicting active decisions stop analysis. Every adopted decision retains its provenance and automated diagnostics.
- Unparseable output is `needs_review`, not automatically factually wrong. A matching human judgment can establish semantic correctness independently of invalid JSON framing. Absent documents are `unavailable`; missing evaluations are pending.

## Denominators and transitions

Each system has the scheduled-task denominator, observed records, pending cells, parsed documents, generation-started count, compilation rejections, skipped known rejections, and their combined exclusion count. This prevents repeated cache cells skipped after an earlier rejection from appearing to be successful compilation or fresh failed executions.

Schema conformance and semantics each have their own repaired, regressed, persistent-failure, and stable-pass labels. A transition involving review/unavailable data is not comparable; old/new status and outcomes remain alongside it, so a newly generated document after an old rejection is visible without calling an unobserved old answer factually wrong. Joint pass requires both properties.

## Local validation

Seven focused tests cover exact identities, separate semantic/schema outcomes, hash-bound adjudication, conflicting reviews, missing/unparseable outputs, transition labels, and the frozen primary cohort versus all-cell sensitivity counts. A smoke analysis of all 1,440 historical records reproduced the source-audit semantic pass counts: ours 25/60, XGrammar 43/60, llguidance 22/60, unconstrained 47/60. These are historical checks, not new optimized results. The simulated new root contained no evaluations and correctly reported all 60 as pending.
