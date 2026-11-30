# Original-60 hidden-schema seed: incremental source review

Scope: first **10 completed** records synced under `experiments/results/20261130_prompt_gepa/original60-hidden-seed-qwen8`. The run is ongoing. This is not a complete 60-task score or a comparison against historical 36/60.

All ten completed documents are schema-valid. Frozen automatic scoring: **5 pass, 2 fail, 3 unscored**. Source review: **6 pass, 3 fail, 1 unresolved**. The overlay preserves automatic scores, exact input/schema/output hashes, raw-file hashes and literal source quotes. No scorer or raw-file changes.

| Task | Source review | Finding |
|---|---|---|
| M140 | Pass | Measurements, identifiers, credentials and notes preserved. |
| M088 | Pass | Accession, storage and provenance facts preserved. |
| M434 | Pass | Escapement count remains source string 42; spring measurement preserved. |
| M368 | Pass | Dive facts and gas mixture preserved. |
| M086 | Pass (automatic unscored) | “strong yellow reaction” is explicitly in the source; shorter reference wording is not uniquely required. |
| M076 | Unresolved | “compromised coating integrity” faithfully states status but omits blistering, scratches and paint-lift details. Whether a status-only summary satisfies this indicated-values task is ambiguous; not credited as a confirmed pass. |
| M364 | Fail | Omits source's mild anise odor. |
| M319 | Fail (automatic unscored) | Corrupts property name into explanatory prose despite explicit request to use schema property names. |
| M179 | Fail | Emits literal `coupe_designation` instead of identifier `A-47`. |
| M418 | Pass | Radio contact measurements and location facts preserved. |

M319 illustrates why schema validity alone is insufficient: additional properties are permitted, so a key beginning `edibility_notes” (as per the request's conditional logic...` validates structurally but does not obey the task's field naming instruction. M086 illustrates the reverse scoring issue: a faithful source phrase should not fail merely because the reference uses fewer words.

The exact decisions are in the cohort's `source_review.json`. Later records are not inferred or scored here; this document and overlay should be extended after further raw sync. M219's previously observed repeated `</think>` content must be reviewed as a failure if it recurs, rather than credited merely because automatic scoring is unscored. No claim about unseen records is made.
