# Local prompt failure trace audit — 2026-12-07

Evidence: synced, inventory-verified runs20261207T035427Z and20261201T201857Z,
raw/evaluations/<task>__ours/result.json and the new run raw/vocabulary.json.
No reruns, counterfactual unmasked generations, or scorer changes in this audit.

## Scalar framing: calendar, M176, M086

At the first scalar hole all three prefer token4913 (`{"`) and emit token1 (`"`)
after masking. Removed mass respectively .99999946, .99984914, .97682840.
They then spell event_date / loft_cohort / foray_batch_id. At the end they prefer
`":`, which is blocked in favor of `"`, then prefer ` :`, blocked in favor of
end-of-turn. This strongly supports an object-answer/scalar-wire mismatch, not
arbitrary copying. It does NOT prove the complete unmasked answer would be correct.
Old prompts explicitly said "without an enclosing field-name object"; old first
holes start directly with a quote and the correct value. New prompts only say
"Return a JSON string". Shared protocol still prohibits field-name answers.
Calendar's later three field-name answers have zero blocked argmax steps; previous
wrong responses may prime this pattern (hypothesis, not a controlled ablation).

M086 also independently omits /site_phytocoenosis with no blocked argmax and mass
2.34e-6. New presence question only names that path, while old presence rendering
included the object's fields. Source says decaying hardwood log and canopy62%.
This is loss of relevant field structure, not evidence of a context-window failure.

## M296 category

First call, input504tokens/context40960: options0brisket,1chicken,2pulled_pork,3ribs.
Model emits1; zero blocked argmax, mass.0001129. Old firstcall emits0 with zero
blocked argmax. Source explicitly says brisket and is present. No earlier calls,
no context exhaustion, and outputcategory correctly matches selectedindex1.
Why the compact prompt changes preference is unresolved. A baseline pass proves
capability under another interface, not a causal theory for this index selection.

## T09 canonical ordering

Compiler canonical_plan.ml sorts object slots. Alphabetical key order is
retention_type,slopes,unit_area_ha,unit_id. Prompt field table instead lists
unit_id,unit_area_ha,retention_type,slopes (source insertion order).
First record:
- prefix {"unit: prefers _id, mask chooses _area (mass~1).
- prefix {"unit_area_ha":12.5,": prefers ret, mask chooses unit (mass.97703).
- prefix {"unit_area_ha":12.5,"unit_id":"CU-01: prefers ",", mask chooses "} (mass~1).
The model tries to continue, not simply stops voluntarily. Starting with unit
already makes preceding optional keys unavailable under canonical ordering.
No context pressure: input1087/context40960; allowance170 versus20outputsteps.
This is observable serialization-order steering; not proof a correct canonical
record is unreachable from the initial state. Correct complete-wire replay remains
a necessary follow-up before alleging an automaton implementation defect.

## Proposed isolated next checks (not implemented)

1. Restore explicit scalar-only/no-key answer framing in the short renderer.
2. Preserve child-field names in complex presence questions, without dumping their
   complete constraints. Keep context and answer encoding unchanged.
3. Order canonical record prompt fields as the actual accepted wire requires and
   explicitly request source-supported optional fields. Test reference-wire
   reachability before changing granularity or key-order enforcement.
4. For category selection inspect controlled index-vs-literal / schema-label
   variants separately; do not conclude from one unmasked wrong index that a
   numeric choice interface is inherently unsuitable.
