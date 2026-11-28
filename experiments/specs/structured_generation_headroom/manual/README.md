# Handwritten structured-generation study

All **24 LMQL programs** are authored, with exact external pattern sidecars and per-case notes. No automatic JSON-Schema-to-LMQL translator or replacement mask engine is used. The upstream LMQL runtime executes the handwritten programs.

The user authorized the revised configuration, parallel authoring, and smoke → pilot → full. H100 setup and pinned-weight download are complete. The stable final CPU release audit passed; frozen-input synchronization precedes smoke → pilot → full.

## What is checked

- Original and manually rewritten backend schemas agree on all **257 frozen oracle probes**, plus targeted cases. The rewrite ledger includes a per-case equivalence argument; finite tests are not a proof over arbitrary inputs.
- All 24 LMQL programs compile. Native CPU fixtures exercise complete valid outputs and terminal failures. Per-case notes/evidence distinguish tested paths from untested combinations.
- XGrammar compiles 24/24 inputs; strict llguidance compiles 15/24. Compilation is not a guarantee of full enforcement. CPU recognizer/token-mask probes expose remaining ignored bounds, uniqueness failures, Unicode differences and final-newline restrictions.
- LMQL uses native prefix masks and, for some assertions, handwritten completed-value checks. A failed check terminates the first attempt with no retry/repair and counts as failure in the headline result.

## Inputs and evidence

- [Original task manifest](../../20261108__schema_stress_24/tasks.json)
- [Manual backend rewrite ledger](schema_rewrites.json)
- [Handwritten LMQL programs and pattern sidecars](lmql/)
- [Manual backend schema inputs](shared/)
- [Task 10 independent audit](lmql/task10proof.md)
- Group A: `lmql/cpu_group_a_checks.json`; group B: `lmql/group_b_cpu_checks.json`; group C: per-case notes and native/oracle test modules.
- Full CPU audits live under `experiments/results/*__structured_generation_manual_preflight*`; later immutable audits record repairs and source refreshes. The final release snapshot identifies exact inputs used for GPU measurements.

The 24 IDs are 10,12,20,25–45. Every `.lmql` file has a `.patterns.json` sidecar; `.md` notes describe requirements/enforcement and limitations. Shared native LMQL helpers and hand-authored checks are under `benchmarking/grammar_headroom/manual_lmql*.py` and are included in measured source snapshots.

## Representation details

The model receives the original schema and produces unconstrained reasoning in every mode. Only final generation uses the decoder/program. LMQL supplies known literals/structure, leaving field values and genuine alternatives to the model. Every nested SDK call retains the complete current prefix and same model; repeated prefills and discarded proposals count toward performance and the shared token budget.

Regex constants are passed as data to avoid the pinned compiler's extra string unescaping. Canonical JSON spellings can differ across handwritten primitives while retaining the same decoded values. Case 32 uses native JSON strings plus decoded pattern checks to preserve Unicode word/digit values. Case 35 explicitly retains valid final-newline values and both PII branches, including an empty array. Descriptions implying a conventional value are not promoted to constants.

Native-library defects remain experimental outcomes. No upstream algorithm is patched. Insertion counters include returned-child reinsertion, not just unique scaffold characters. Final-program execution may include child-query compilation and Python checks; end-to-end/model-work measurements include all of these costs.

## Pipeline

One Qwen3-8B; four modes; one primary attempt per cell; separate warm-cache timing phase. Smoke: schema35 ×4. Pilot: schemas10/35/38/40/44 ×4, plus four warm35 cells. Full:24×4 cold +24×4 warm =192 cells. Smoke/pilot remain separate cohorts. Raw GPU data is synced and verified on the Mac before local analysis/site publication. Manual input/code hashes must match between phases; any change requires a new verified cohort.

[Final release CPU audit](../../../results/20261110T044100Z__structured_generation_manual_preflight_release/summary.json): stable inputs, all257 frozen probes agree and20 supplemental probes are retained. Native whole-program positive fixtures cover all24; root32 also exercises Unicode values and root35 verifies final-LF values under the actual native constraints.
