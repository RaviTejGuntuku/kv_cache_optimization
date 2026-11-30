# Original-60 hidden-schema seed: incremental source review

Scope: first **52 completed** records synced under `experiments/results/20261130_prompt_gepa/original60-hidden-seed-qwen8`. The run is ongoing. This is not a complete 60-task score or a comparison against historical 36/60.

Fifty records contain schema-valid documents; T20 and M287 are expected compiler policy rejections with no documents. Source review: **36 pass, 13 fail, 1 unresolved, 2 unavailable (policy rejections)**. The overlay preserves automatic scores, exact input/schema/output hashes, raw-file hashes and literal source quotes. No scorer or raw-file changes.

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

## Extension through result 00031

Additional source-confirmed passes: M293, M358, M176, B-sp266, calendar-event, M277, M467, M446, M290, T12, S03, M042, M052 and M253. T12 explicitly asks us to generate a conforming log ID, so AR-123456 is permissible.

Additional failures:

- M462 omits explicit registry and documentation facts.
- T06 copies the aisle into inventory_batch_id without source evidence for that identifier (automatic unscored → reviewed failure).
- T09 omits all three units’ retention types and slope measurements.
- B899 omits the list endpoint and copies a 300-second tolerance into the wrong toleration.
- B451 swaps routing-rule order, which alone is harmless, but changes frontend port **http** to **80**, which is not harmless. The failure verdict does not depend on reference array order.
- B831 omits the explicit 75-percent utilization target.

T20 is kept separate from semantic failures: the compiler rejects uniqueness over array-containing records under the declared policy, and no model document exists. Later records remain pending review.

## Extension through result 00052

Four source-valid outputs require interpreting the automatic mismatch rather than accepting its literal comparison:

- **M262:** the three complete mitigation actions use gerunds directly from the source. Pass.
- **M272:** “flyback chronograph function” and “subsidiary small-seconds register at 9 o'clock” are source quotes; the schema permits free strings, not a vocabulary restricted to shorter reference labels. Pass.
- **M274:** source explicitly says no floating coating was used; `floating_coating: false` is a supported fact even though reference omits it. Pass.
- **T11:** source supplies identifier `042581` and asks that it appear in boundary_ref “as appropriate”. The string has only minLength4; `CPE-` is not required. The returned `042581` is valid source extraction. Pass.

M219 repeats the malformed notes content previously diagnosed and is a failure, not an unscored positive. M296 omits sugar concentration and presentation score; M304 omits maintenance work notes. T03 appends thirteen invented user records after the three true records. All four are genuine semantic failures. M287 is the second policy rejection, separate from factual failures. Remaining new source-confirmed passes are M267, M276, M284, M286, M269, M283, M324, T10, T14, T15, T17 and T19.

The current 36 confirmed passes are an **incomplete-suite count**, not a paired improvement claim over the historical 36/60. Historical sampling versus this greedy run is a confound; matched source reviews and all 60 records are needed before comparison. M076 remains unresolved without changing the prior interpretation.
