# Matched Qwen3-14B prompt regressions

Scope: frozen feature60 earlier main versus v2 snapshot, reasoning off, resident
artifacts for constrained methods; unconstrained has one uncached execution in
v2 only. No cross-run borrowing of unconstrained outputs. Source/schema/outputs
remain immutable. All three examples lack field descriptions in both runs.

| Task/field | Earlier ours | V2 ours | V2 XGrammar | V2 plain |
|---|---|---|---|---|
| M052 /speleothem_density_per_km | 320.0 | omitted | 320.0 | 320.0 |
| M120 second material code / quantity | MAT-FE02 / 3 | MAT-HD34 / 12.5 | MAT-GE02 / 3 | MAT-FE02 / 3 |
| M319 /toxicity_assay_performed | true | false | true | true |

These are field-level judgments from the source, not necessarily whole-document
automatic verdicts. M319 baselines have automatic review flags for additional
source-supported edibility text; this does not make their Boolean wrong.

M052 earlier call6 retained preceding answers and gave numeric bounds plus a
longer optional extraction instruction. V2 asks an independent value-or-missing
question and shows only the number type. It returns the missing sentinel although
the source explicitly gives320.0. Both interfaces allow omission. The observations
do not isolate whether history, instruction wording, or other prompt changes caused
this regression; “or excluded” appeared in the successful earlier interface too.

M120 earlier call9 for /materials_list/1/material_code follows the first material,
batch, expiry and quantity answers in the exact saved model input. V2 asks the
same indexed path with a short independent question, without the already-extracted
record. It repeats the first record. The audited answer's mask did not block raw
argmax. Lost record grounding is a plausible mechanism, not a controlled proof.
XGrammar independently has identifier-copying errors; plain output gets these
fields right. Do not call XGrammar's entire output correct on this task.

M319 is call1 in both interfaces. Therefore lost prior conversation cannot explain
its regression. Earlier menu uses “present: true; value: true” and a longer system
instruction; v2 uses JSON-shaped menu entries and a shorter question. Indices map
to identical semantic values:0absent,1false,2true. Earlier answer2, v2answer1.
Formatting/system-instruction sensitivity is a hypothesis; descriptive-name absence
cannot explain the difference because the field name was unchanged.

The website /feature60-review exposes cohort/model/cache/task/field deep links,
exact model inputs and outputs, and recorded mask evidence. Missing measurements
are not reconstructed. This cohort comparison is observational, not a single-factor
ablation, and does not establish that field descriptions are necessary.
