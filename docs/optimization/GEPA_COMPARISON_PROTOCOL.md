# GEPA confirmation versus historical controls

**Historical scores are descriptive feedback, not a prompt-only causal ablation.**
The prior36/60 ours and44/60 XGrammar results used sampling
(temperature0.6, top-p0.95, top-k20). Current typed-template confirmation uses greedy
decoding. Source revision, prompt interface and some implementation details also
changed. All use the same pinned Qwen3-8B and original60 tasks, reasoning off.
Do not attribute a difference solely to GEPA, templates, or masks; do not compare
these historical latency measurements as a matched speedup.

The seed bundle was retained by the first GEPA searches. Its subsequent evaluation
is a **typed-seed confirmation**, not evidence that GEPA discovered a better prompt.
Repeated optimizer training/validation calls are not independent tasks or extra
confirmation samples. Report unique task IDs and the frozen confirmation once.

## Authoritative identities and sources

All paths below are repository-relative. Original task/source/reference manifest:
`experiments/specs/targeted_semantic60/tasks.json`, file SHA256
`a7b13ee6001b6cffeb7520c04e9996dcba77a065729a9fb1bf072c755bf0566a`.
Model: `Qwen/Qwen3-8B`, revision
`b968826d9c46dd6066d109eabc6255188de91218`.

| Cohort | Raw records and manifest | Scoring evidence |
|---|---|---|
| Prior best ours36/60 | `experiments/results/20261129_original60_semantic_questions/manifest.json`; `evaluations/*.json` under the same directory | `experiments/specs/targeted_semantic60/semantic_questions_source_review.json`; verified derived `report/summary.json` |
| Historical XGrammar44/60 | `experiments/results/20261129_targeted60_l40s/shard-*/manifest.json`; **only** `shard-*/rep-2/evaluations/*__xgrammar_ordered__resident.json` | Same semantic-questions source-review profile; other repetitions/conditions remain sensitivity data, not selectable replacements |
| Current hidden typed seed | `experiments/results/20261130_prompt_gepa/original60-hidden-seed-qwen8/manifest.json`; `documents/*/result.json` | `optimizer_semantic` preserves automatic verdict; separate `source_review.json` binds source adjudication to exact result/output hashes |
| Earlier hidden greedy12 | `experiments/results/20261129_prompt_modes/results/semantic_questions-omit-greedy/manifest.json`; `evaluations/*.json` under that directory | `experiments/results/20261129_prompt_modes/source_review.json` |

Prior best ours source revision: `4c8dfc2bf1415c56a37fee773f5e0fb780147a72`.
Earlier hidden12 source: `cceadac867f2052a83b1ec654d6e7183a9d47ca2`.
Current original60 typed seed source: `9c7219c0ade6bf036d6e703f4eb1e6c4240d6044`.
The34-new-task feature60 scorer is **not** the scorer for these original60 cohorts.
The feature-focused60 is a different task population and cannot inherit these
whole-cohort historical numbers.

## Which score is being compared?

Recomputed locally from saved raw outputs with the unchanged frozen scorer:

| Cohort | Automatic only: pass / fail / review / unavailable | Earlier manual profile | Full exact-output source review |
|---|---|---|---|
| Prior best ours,60 | **29 /25 /4 /2** |30 /25 /3 /2 | **36 /22 /0 /2** |
| Historical ordered XGrammar,60 | **33 /13 /10 /4** |43 /13 /0 /4 | **44 /12 /0 /4** |
| Earlier hidden greedy12 | **7 /4 /1 /0** | Not the reported9/12 source-reviewed score | **9 /3 /0 /0** |

The earlier manual profile is
`experiments/specs/targeted_semantic60/manual_review.json`.
Thus older summaries showing30 and43 were already partly adjudicated; they are
not pure automatic scores. The36 and44 incorporate further source review without
regenerating documents. Keep all three profiles distinguishable.

Frozen automatic implementation:
`implementation/targeted_semantic_scoring.py`, SHA256
`5a91d7763bbc3108cf03e6fec799b9c18aaefa0dd9eba9d9a6823446ccf77add`.
Frozen rubric file:
`experiments/specs/targeted_semantic60/semantic_rubrics.json`, SHA256
`82d364833aa293a1f449fb30ee30ee79c5761f5367b049369f3db5e1423f2cb2`.
Full prior review profile SHA256:
`aa68d12ff5e8f599feabafc11047418f085fec9ad32faaae7cfb8e17a1c07ea3`.
Earlier hidden12 review profile SHA256:
`9a1d923dfbd95cd1beb1517dc66e6bf3a22958d7f48500daa10ecb7e7f675e31`.

## Applying reviews without changing the oracle

1. Verify manifest task-file hash, model/revision, reasoning, unique scheduled IDs,
   and each record's schema/source content. Preserve the raw record file hash.
2. For parseable output, run the frozen automatic scorer independently of schema
   validation. Keep its issues/status alongside any reviewed result. Missing output
   is unavailable; unparseable output needs separate source review, not automatic
   factual failure. Never promote a reservation without a result to a pass.
3. Apply only active, exact-output review decisions. Reject conflicting decisions;
   do not inherit a prior task-level pass when the newly generated answer differs.
   Preserve reviewer identity: some older decisions are user adjudications, later
   source audits are agent reviews, not blinded human evaluations.
4. **Hash conventions differ.** Historical/manual and prompt-mode overlays use
   `experiments.analysis.targeted60_adjudication.output_hash`: SHA256 of
   `json.dumps(output, ensure_ascii=False, sort_keys=True)` bytes. The current GEPA
   source-review overlay uses SHA256 of the **exact output wire UTF8 bytes** and
   separately binds compact ASCII-escaped source/schema hashes plus the raw result
   file hash. Use each profile's declared algorithm; never join hashes by name alone.
5. For current GEPA reviews also verify `task_id`, `input_sha256`, `schema_sha256`,
   `raw_result_sha256` and manifest hash before applying `decision`. Preserve
   `unresolved` instead of rounding it up to success. The overlay can grow while
   raw results sync; report the exact review-file hash and completed-task snapshot.

`experiments.analysis.optimization_semantic_report.evaluate(row, task, reviews)`
provides historical identity checking, automatic scoring and historical review
matching. Its `build_report` assumes old `manifest.tasks` and `evaluations/`
layout, so **do not point it unchanged at a GEPA run**: GEPA uses `manifest.split`
and `documents/*/result.json`. Build the joined view in memory without rewriting
raw records or manufacturing an old-format manifest.

## The fixed12 comparison

The same ordered12 IDs are frozen in
`experiments/specs/prompt_optimization_tacc/split.json:screen` and the earlier
hidden-greedy manifest:

`M-eval-140`, `S03`, `M-eval-176`, `M-eval-052`, `M-eval-262`, `M-eval-253`,
`M-eval-286`, `T17`, `T03`, `B-kb_159_Normalized`, `B-kb_899_Normalized`,
`B-kb_1095_Normalized`.

Earlier9/12 failures were **T03, B-kb_899, B-kb_1095**; all12 documents were
schema-valid. The earlier hidden **sampled** mode scored8/12 after review and must
not be confused with this greedy control. Earlier visible greedy scored4/12.

Extract current Qwen8 typed-seed results for precisely these12 from its original60
confirmation; do not regenerate them just to create a second screen. Until all12
are present, compare only the common completed task set and show pending cases.
The old hidden greedy run had no versioned template bundle, so it is a historical
unoptimized-interface control, **not proven byte-identical to the current empty
bundle**. A clean typed-seed versus empty-bundle ablation requires both bundles on
the same current source/runtime/greedy configuration and identical12 task IDs.
New matched visible/hidden model screens use greedy throughout. Model and precision
must remain separate strata; NemoNF4 is not a Qwen8 control.

## What the final comparison should show

Use60 scheduled tasks as denominator; report schema pass, semantic pass, joint
pass, unresolved review, compiler rejection, runtime/deadline/context failure and
pending separately. Prior best ours:58 schema-valid,36 joint passes,2 intended
rejections. Historical XGrammar:54 schema-valid,44 semantic passes,42 joint passes,
4 **known-loop skips**. These skips are not newly observed timeouts. Historical
XGrammar jump-forward was off; this is not the new optimized baseline measurement.

For current versus each historical control, show paired task transitions
(repaired/regressed/stable pass/persistent fail) only when both semantic outcomes
are determinate. Keep all unavailable/review cases visible. Do not remove difficult
schemas or count every optimizer evaluation as a new task. A factual improvement
must not conceal schema-invalid success or silently weaken the declared contract.
