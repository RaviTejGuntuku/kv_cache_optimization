# Original-60 hidden-schema seed: completed source review

All **60 result records** are locally available under `experiments/results/20261130_prompt_gepa/original60-hidden-seed-qwen8`. Final outcome: **58 schema-valid generated documents, two expected compiler rejections, no runtime errors or deadlines**.

| Semantic measure | Pass | Fail | Unresolved | No document |
|---|---:|---:|---:|---:|
| Frozen automatic scorer | 32 | 18 | 8 | 2 |
| Source-grounded review | **38** | **19** | **1** | **2** |

Confirmed semantic success is 38/60 overall (63.3%) or 38/58 generated documents (65.5%). M076 remains unresolved; counting it as a pass would give 39, but this review does not do that. T20 and M287 are compiler policy rejections, not semantic failures.

The exact-output overlay preserves every automatic result, input/schema/output identity, raw artifact hash and literal source quotations. No scorer, generation or raw files changed. The following sections retain the staged audit findings; the completed totals above supersede their earlier partial counts.

## First ten records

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

The exact decisions are in the cohort's `source_review.json`. All later records are reviewed in the extensions below. M219's previously observed repeated `</think>` content must be reviewed as a failure if it recurs, rather than credited merely because automatic scoring is unscored. All 60 records are now present.

## Extension through result 00031

Additional source-confirmed passes: M293, M358, M176, B-sp266, calendar-event, M277, M467, M446, M290, T12, S03, M042, M052 and M253. T12 explicitly asks us to generate a conforming log ID, so AR-123456 is permissible.

Additional failures:

- M462 omits explicit registry and documentation facts.
- T06 copies the aisle into inventory_batch_id without source evidence for that identifier (automatic unscored → reviewed failure).
- T09 omits all three units’ retention types and slope measurements.
- B899 omits the list endpoint and copies a 300-second tolerance into the wrong toleration.
- B451 swaps routing-rule order, which alone is harmless, but changes frontend port **http** to **80**, which is not harmless. The failure verdict does not depend on reference array order.
- B831 omits the explicit 75-percent utilization target.

T20 is kept separate from semantic failures: the compiler rejects uniqueness over array-containing records under the declared policy, and no model document exists. The following sections complete the review.

## Extension through result 00052

Four source-valid outputs require interpreting the automatic mismatch rather than accepting its literal comparison:

- **M262:** the three complete mitigation actions use gerunds directly from the source. Pass.
- **M272:** “flyback chronograph function” and “subsidiary small-seconds register at 9 o'clock” are source quotes; the schema permits free strings, not a vocabulary restricted to shorter reference labels. Pass.
- **M274:** source explicitly says no floating coating was used; `floating_coating: false` is a supported fact even though reference omits it. Pass.
- **T11:** source supplies identifier `042581` and asks that it appear in boundary_ref “as appropriate”. The string has only minLength4; `CPE-` is not required. The returned `042581` is valid source extraction. Pass.

M219 repeats the malformed notes content previously diagnosed and is a failure, not an unscored positive. M296 omits sugar concentration and presentation score; M304 omits maintenance work notes. T03 appends thirteen invented user records after the three true records. All four are genuine semantic failures. M287 is the second policy rejection, separate from factual failures. Remaining new source-confirmed passes are M267, M276, M284, M286, M269, M283, M324, T10, T14, T15, T17 and T19.

The current 36 confirmed passes are an **incomplete-suite count**, not a paired improvement claim over the historical 36/60. Historical sampling versus this greedy run is a confound; matched source reviews and all 60 records are needed before comparison. M076 remains unresolved without changing the prior interpretation.

## Final eight records

- **B97: fail.** `/healthz` and `/metrics` lose their leading slashes. Failure does not depend on interpreting selector rewrites.
- **B95: fail.** Aggregation selector is missing and permission rules are not preserved.
- **B859: fail.** List-level resource version and collection self-link are copied into each individual binding without source support. This is an unsupported scope transfer, not a wording difference.
- **B159: pass.** All source facts are preserved. The annotation key is unspecified in the source, so its differing key is not a factual failure.
- **B1028: fail.** Omits the explicitly empty managed-fields set and adds a second unsupported empty topology term.
- **B1095: fail.** Missing app=myapp selector and wrong deployments API group are definite failures, regardless of other representation questions.
- **B-o60293: fail.** GSSAPI is replaced by PLAINTEXT in the SASL-mechanism field; disabled networking/Kerberos facts are omitted. Unspecified secret names are not the failure basis.
- **B47: pass.** All audit endpoint, policy and throttle facts preserved.

## Fixed 12-task subset

Using exactly the task identities from the Nemo control, this Qwen3-8B run has **12/12 schema-valid, 9 semantic passes and 3 failures**. Failures are B899, B1095 and T03. Passes are M140, M176, S03, M052, M253, M262, M286, T17 and B159. These are a subset of the full60 results, not an additional execution. Nemo's source-reviewed 4/12 is a different model/precision control and does not isolate any one causal change.

## Historical 36/60 comparison

The completed new source review has **38 confirmed passes versus the reported historical 36**. That is a descriptive count difference, **not a controlled +2 improvement claim**: historical sampling versus current greedy decoding, implementation/prompt version, and manual-review coverage differ. In particular, this review explicitly accepts source-valid alternative representations such as T11's unprefixed identifier and B159's unspecified annotation key. Equivalent criteria must be applied to historical exact outputs before attributing changes to the interface. The current winner remains the unchanged seed, so this confirmation is not evidence that GEPA improved the prompt. No timing or baseline superiority is inferred from semantic counts.
