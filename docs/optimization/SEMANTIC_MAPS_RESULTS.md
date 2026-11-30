# Original60 scalar-map follow-up: completed results

Completed2026-11-29. Qwen3-8B, reasoning off, one generation per task, no retries. Measured source `ccf6d796d094592cd63100789ad7241eaa9d517c`. One L40S48GB, $1.09/hour; pod `b48ocqs0aju9cv` stopped after full verified sync. Exit code0.

## Outcome and decision

**Schema conformance preserved; no whole-document semantic improvement.** Do not promote this candidate as a semantic win.

| Outcome, out of60 | Previous semantic questions | Scalar maps + union metadata |
|---|---:|---:|
| Schema-valid documents | 58 | 58 |
| Intended compiler rejections | 2 | 2 |
| Runtime failures/deadlines | 0 | 0 |
| Source-reviewed semantic passes | 36 | 35 |
| Source-reviewed semantic failures | 22 | 23 |

The two rejections remain M-eval-287 and T20. T17 is the only pass→fail transition; there are no fail→pass transitions. Its requested `required` value is explicitly `sample_events`, but the new output says `required`. This is a real extraction regression, not task ambiguity.

Historical controls under the same exact-output review criteria: old ours26 semantic passes, XGrammar44, llguidance22, unconstrained48. These are saved correctness controls, not fresh matched timing results. See [previous results](SEMANTIC_QUESTIONS_RESULTS.md) for historical missing/skipped cases and schema outcomes.

## What improved within failing documents

Automatic failed fact checks in the six targeted Benchson cases fell from32 to10. **All six still fail whole-document semantics.** These diagnostic counts include structured field checks and are not a fixed-denominator accuracy measure; unresolved extras/paraphrases are separate reviews.

| Task | Previous failed checks | Current failed checks | Remaining example |
|---|---:|---:|---|
| B-kb_899 | 12 | 1 | Omitted top-level selfLink |
| B-kb_97 | 4 | 4 | Wrong selector label; missing timestamp and URL slashes |
| B-kb_95 | 3 | 2 | Missing selector map and incorrect rule count |
| B-kb_859 | 6 | 1 | Labels copied into annotations |
| B-kb_159 | 3 | 1 | Label copied into annotations |
| B-kb_1028 | 4 | 1 | `VolumeBindingImmediate` instead of source `Immediate` |

The map representation helps recover explicit entries, but does not solve source association, omission decisions or complex-list counts. Preserve these partial gains without claiming the end-to-end target is met.

## Scope confound and invariant

The frozen candidate changes two things: atomic scalar-map answers **and expanded union constraint descriptions** in some non-map questions. The latter comes from the shared metadata helper. It affects optional scalar unions and lists with union item schemas. T17's first changed question is a nullable notes field; its later answer changes.

Thus this is not a clean map-only causal ablation. Non-map mask logic is unchanged for identical constructor/budget/vocabulary/prefix; changed answers can still change downstream states. See [scope audit](SCALAR_MAP_COHORT_SCOPE.md). No schema, mask or prompt changes were deployed midway through the run.

## Measurements and provenance

Across58 generated documents, median preparation4.422s, initialization0.083s, generation6.061s, independent validation0.080s. Median output latency including preparation but excluding validation11.040s. Maximum generation108.512s. Hardware host differences and multiple prompt changes preclude attributing the timing difference solely to maps.

Raw data, per-question prompts, per-token mask diagnostics, source archive, session/launch metadata and logs: `experiments/results/20261129_original60_semantic_maps/`. Guard verification found zero post-sync differences for the checkout and the full remote artifact tree. Website: `/optimization-original60?cohort=semantic_maps`.

The first scoring profile produced35 pass/22 fail/1 review/2 unavailable. The remaining review was B-kb_831, whose new output adds an absolute target value75 alongside the requested75% utilization target. Applying the same source criterion as before gives a failure, yielding35/23/2. This exact-output agent decision is in `experiments/specs/targeted_semantic60/semantic_maps_source_review.json`; raw/automatic scores and first-profile summaries remain unchanged.

## Evidence-selected next work

An independent trace audit confirmed that ancestor static references cause source field descriptions to disappear from prompts. Actual B159/B859 annotation questions lacked their schema descriptions. A CPU-only repair now restores reference-aware metadata; it is **not included in this GPU cohort and has no measured semantic result yet**. The full-description repair initially overflowed the saved B899 context; deterministic leading-sentence annotation recovery fixes this in CPU replay. All58 saved paths fit, with maximum30,964tokens including saved output. Future model choices can take different paths; this is not a learned accuracy or universal context-bound result.

Keep schema enforcement unchanged. Next experiments should isolate this defect and any category/framing changes, include unchanged success controls, and retain regressions. [Research](SEMANTIC_INTERFACE_RESEARCH.md), [task-quality audit](EXTRACTION_TASK_QUALITY_AUDIT.md), and [sampling audit](SEMANTIC_SAMPLING_AUDIT.md) identify further hypotheses and limits. Neither references nor baseline agreement are unquestionable factual oracles; neither a single bad prompt nor a shared failure proves intrinsic model incapacity.
