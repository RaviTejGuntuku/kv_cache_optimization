# Original60 semantic-question evaluation

Completed 2026-11-29, Qwen3-8B, reasoning off, ours only, no within-document retries. Frozen measured source: `4c8dfc2bf1415c56a37fee773f5e0fb780147a72`. RunPod L40S48GB; session stopped after completion and verified sync. Raw data: `experiments/results/20261129_original60_semantic_questions/`.

## Schema conformance is the invariant

**58 schema-valid documents; two intended compiler rejections; zero runtime failures or deadlines.** M-eval-287 and T20 remain unsupported by the declared structural rule. Do not count rejected schemas as invalid generated documents. These tests support the implementation contract; they do not establish a formal proof.

## Source-reviewed correctness

| Configuration | Schema-valid documents | Semantic passes | Both | Semantic failures | No scored document |
|---|---:|---:|---:|---:|---:|
| Current ours | 58 | 36 | 36 | 22 | 2 |
| Historical ours | 52 | 26 | 26 | 26 | 8 |
| Historical XGrammar, ordered | 54 | 44 | 42 | 12 | 4 |
| Historical llguidance | 31 | 22 | 22 | 9 | 29 |
| Historical unconstrained | 57 | 48 | 46 | 12 | 0 |

All denominators are60. Baselines are saved results, not fresh paired measurements. Historical XGrammar includes four cases skipped for known loops; llguidance includes26 known-rejection skips and three known-loop skips. These are **not new observed timeouts**. Historical ours skipped eight known rejections. Independent semantic evaluation may pass outputs that violate the schema.

On cases with scored old/current outputs: **11 repaired, five regressed,21 stable passes,15 persistent failures**; eight are not directly comparable. Thus net improvement is not universal recovery.

The first scoring profile reported current30 pass/25 fail/3 review/2 unavailable and historical ours25/XGrammar43/plain47 passes. The new exact-output source audit yields the table above. Those six additional current passes are **scoring corrections, not a second generation or a model improvement**. The same criteria upgrade historical ours, XGrammar and plain by one each. Original summaries remain in `first_scoring_profile/`; raw outputs and automatic diagnostics are unchanged. These judgments are explicitly agent source reviews, not human or blinded adjudication.

Reproduce the report:

```sh
.venv-structured-gen/bin/python -m experiments.analysis.optimization_semantic_report \
  experiments/results/20261129_original60_semantic_questions \
  --out experiments/results/20261129_original60_semantic_questions/report \
  --reviews experiments/specs/targeted_semantic60/semantic_questions_source_review.json
```

## Current-run timing

Across58 generated documents, seconds:

| Component | Median | Maximum |
|---|---:|---:|
| Schema preparation | 3.226 | 11.312 |
| Generator initialization | 0.059 | 0.758 |
| Generation | 4.354 | 64.123 |
| Independent validation | 0.062 | 0.370 |
| Output latency, including preparation, excluding validation | 8.374 | 68.133 |

Component medians do not add to the median total. No speedup against historical timing is claimed. Per-question prompts and removed-mass measurements remain inspectable on the website.

## Follow-up implementation, not included in these scores

Several Benchson maps were included and then immediately closed empty through an unmasked stop choice. The next candidate asks for the whole independent scalar mapping once, retaining native key/value constraints, property bounds, duplicate-key checks and completion reservations. Optional maps keep their presence decision; a key named `missing` is ordinary data.

CPU evidence:43 focused renderer/lowering/generation/map tests passed; all six real Benchson schema reference fixtures are reachable. An actual Qwen tokenizer smoke accepted the scripted map in one call/10 mask steps, with a schema-valid result. This is **not model accuracy evidence**. Malformed cyclic procedure artifacts are rejected before runtime-ready. Broader checks exposed two stale stream test doubles missing the existing prompt-style argument; updating those doubles restored16 relevant tests without production changes.

The stopped instrumentation pilot remains separate: its auxiliary integer syntax diagnostic rejected legal integral decimal spellings. The corrected run measures the actual full mask, with the enforced constraints unchanged. Pilot and final records are never pooled.

Next: evaluate this narrow candidate, retain regressions, and test model variation once the interface stabilizes. No semantic gain may weaken schema conformance. Remaining errors may reflect model limits, but baseline successes and alternative prompt results must be considered before attributing them solely to intelligence.
