# Prompt-mode source review — final stopped-session snapshot

**Final review covers all 93 synced result cells.** The sections below retain the initial and intermediate audit history; the final section supersedes their pending counts.

Reviewed the first **44 synced result cells**, grouped into **32 unique (task, exact-output-hash) pairs**. Configuration/model labels were not used to decide correctness. The review pools every available configuration; it does not compare unequal completed task sets or nominate a winner.

The source and inclusion instructions are authoritative. The external reference is a check, not an exact-string oracle. The proposed overlay is `experiments/results/20261129_prompt_modes/source_review.json`: each decision includes source quotations, original automatic statuses/issues, output hash, and raw-record hashes. Neither the frozen review profile, matrix specification, nor raw outputs was modified.

## Three proposed corrections

| Task / output hash prefix | Automatic judgment | Source review | Why |
|---|---|---|---|
| M-eval-262 / `b6219d92b9` | Needs review | Pass | Gerund forms preserve all mitigation actions and facts. |
| M-eval-262 / `017ffd5e56` | Fail: 4 entries versus 3 | Pass | Separating “installing waterbars” from “recontouring each skid trail to prevent erosion” preserves the source's compound action. The schema and task do not require exactly three list entries. |
| B-kb_159_Normalized / `74371b4172` | Fail: annotation key differs | Pass | The source supplies an annotation's prose but does not specify its key. `example.csi.driver.description` contains the supplied annotation text; all other supplied facts, including generation=1, are present. A trailing sentence period is harmless. |

These decisions apply only to the full hashes recorded in the overlay, regardless of which configuration produced them. A different future output needs its own review.

## Failures retained

- **M140:** omitting the explicitly measured 2.7-ohm resistance remains an extraction omission.
- **M176:** `loft_cohort` instead of Brighton-Valley-2026, or long-distance instead of middle-distance, changes a supplied fact.
- **M253:** `precision ` / `precision”` are not the exact controller value. The added bark score also violates the explicit instruction not to include it.
- **M286:** oolong is not the supplied herbal tea.
- **T03:** duplicating users to make 16 records is not a valid regrouping of three source users.
- **T17:** the schema really has a string-valued property named `required`; the source explicitly says `required: sample_events`. Omitting it or returning `required` is a semantic error, not a schema-keyword misunderstanding in the scorer.
- **B159:** labels copied into annotations, missing generation, and whitespace-altered property names remain errors. This differs from the permissible annotation-key choice above.
- **B1095:** missing `app=myapp` object selection and changing unrestricted pod scope to Cluster contradict the source.
- **B899:** missing the explicitly supplied list endpoint remains an omission; a harmless high-performance hyphen variation does not change that decision.

Five unique task/output pairs have **no completed document** because of a deadline or runtime error. They remain unavailable, not semantic successes. Partial generated text is not promoted.

## Snapshot totals and limits

Across the 32 unique pairs: **11 source-reviewed passes, 16 fails, 5 unavailable**. These are deduplicated review counts, not per-configuration benchmark rates. Eight of the passes already passed automatically; the three changes above are proposed scoring corrections.

The matrix was still running at review time. This is an initial auditable overlay, not final coverage of 96 cells. Update it once all results are locally synced; preserve prior exact-hash decisions and inspect every new unique output. Apply the overlay explicitly and present automatic and reviewed results separately. Only compare configurations on their common completed task intersection.

## Refresh: 74 synced cells

Reviewed six additional unique outputs, bringing coverage to **74 cells / 38 unique pairs**. All prior 32 verdicts are preserved. The new decisions are one source-faithful M176 pass and five failures: empty T03 user list, two B1095 policy/field corruption variants, and two B899 missing endpoint/record variants. There are no new paraphrase corrections in this refresh.

Updated deduplicated totals: **12 passes, 21 fails, 5 unavailable**. These remain mode-neutral review totals, not a configuration ranking. The same three proposed automatic-score corrections above remain. Input hashes use the report's canonical `json.dumps(sort_keys=True,separators=(comma,colon),ensure_ascii=True)` UTF-8 SHA-256 convention; content and prior verdicts are unchanged. The final 96-cell review is still pending.

## Final review: all 93 synced result cells

The approved session has stopped. Reviewed all **93 available result cells**, grouped into **41 unique task/output-hash pairs**. The three remaining administrative cells (two started, one not started) receive **no semantic verdict**; they are not silently counted as semantic failures or successes.

The final three newly observed pairs are two no-document outcomes (B1095 runtime failure and B159 deadline) and one genuine B159 failure: escaped JSON fragments appear inside property names instead of the source-specified API fields. Prior 38 exact-hash verdicts and reasons are unchanged.

Final deduplicated review totals: **12 passes, 22 fails, 7 unavailable**. All 93 cells inherit only their exact task/output-hash decision. No additional paraphrase corrections were warranted: the same three corrections documented above remain (two M262 action-list representations and one B159 unspecified annotation key).

This review does not choose a configuration. Configuration comparisons belong in the report, using matched task sets and explicit administrative censoring. No verdict was based on mode identity, relative ranking, or whether a correction would help a particular configuration. The source, frozen scoring profile, raw measurements, and experimental specification remain unchanged. Canonical input hashes were checked for all decision rows.
