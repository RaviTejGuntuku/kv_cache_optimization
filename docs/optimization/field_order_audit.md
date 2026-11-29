# Field-order audit (read-only)

JSON Schema object validation does not impose field order. Our generator chooses a serialization order, which changes the model's conditioning and when optional fields can be omitted. This is an implementation choice, not an additional standard constraint.

## Current rules and affected schemas

- `implementation/compiler/lower.ml:895`: ordinary objects explicitly partition required fields before optional fields, preserving declaration order within each partition. The comment intends required facts to supply context for optional choices. Dependency lowering repeats the partition at line 1230.
- `implementation/compiler/canonical_plan.ml:104`: unique-record construction sorts fields lexically. This intentionally gives equal objects identical wires even across union branches with different declaration orders. Removing that sort independently per branch would make byte-based uniqueness unsound.

Read-only helper `experiments/analysis/field_order_audit.py` scans the frozen original 60 tasks and 52 saved prepared artifacts:

| Measure | Tasks |
|---|---:|
| Source contains an object whose required-first order differs from declaration order | 28/60 |
| Saved ordinary/count-object slots differ from a source object with the same key set | 32/52 artifacts |
| Source unique-record lexical order differs from declaration | 2/60: T09, T20 |
| Saved canonical-record artifact | 1/52: T09 |

The 32 count is a key-set match audit, not proof of 32 ordinary root reorderings: it includes conditional branches whose requirements change, and equal key sets can appear at multiple source locations. The 28 source count is exact for explicitly written `properties` nodes; it does not resolve references or infer branch requirements. T20 is currently excluded by policy.

## Motivating differences

| Task | Our order | Historical XGrammar ordered output (rep 0, resident) |
|---|---|---|
| M-eval-140 | Required inspector subtree precedes optional keel resistance, although keel is declared first. | Keel resistance appears before inspector, matching declaration order. |
| M-eval-277 | Branch-required thinning/buffer/retention fields move before optional compartment ID and other optionals. | `harvest_type` first, then `plan_id`, `compartment_id`, basal area, target volume, retention. This is **not** pure declaration order either. |
| T09 unique cut unit | `retention_type`, `slopes`, `unit_area_ha`, `unit_id`. Choosing `unit…` skips both earlier optionals. Closing after unit ID is then deterministic. | `unit_id`, `unit_area_ha`, `retention_type`, `slopes`, matching source declaration order. |

These are observed saved outputs, not a claim about every XGrammar grammar/version. T09's baseline output also contains unexpected root fields, so its serialization example must not be equated with schema conformance. Evidence lives under `experiments/results/20261129_targeted60_l40s/shard-*/rep-0/evaluations/*__xgrammar_ordered__resident.json`.

M140's omission, M277's optional omissions, and T09's early skip are consistent with order effects, but CPU inspection cannot establish that changing order improves semantics. All alternatives remain present in the current constructors; model choice can skip optional facts that a schema does not require.

## Proposed separate-cohort lowering (not implemented)

1. Retain original declaration ranks through normalization and reference expansion; append undeclared required/promoted keys deterministically after declared keys. Plain independent object slots use those ranks, without required-first partitioning.
2. Preserve actual generation dependencies: a dispatch controller precedes fields whose value languages depend on it. Use a stable topological ordering, choosing the lowest declaration rank among ready fields. Do not invent an edge solely because a field is required.
3. Presence implications alone need not force value order: the current presence bookkeeping can retain include/omit alternatives and propagate requirements. Recompute slot indices after ordering. For cycles, keep the existing feasible presence-group representation; never break a cycle by discarding alternatives. Controllers involved in genuine value-dependency cycles require the existing AOT-supported construction, not a new runtime search.
4. For unique records, define **one shared field-rank table for the complete equality domain**, including all overlapping branches. Derive that table from stable first declaration occurrence across the domain; resolve ties deterministically. Compile every branch using the same rank table, recursively for nested objects. Canonical scalar encodings remain unchanged. Thus equal objects still have identical byte representations; using each branch's private order would be incorrect.
5. Rebuild canonical DFAs, exclusions/capacity tables, minimum costs and dependency indices from the reordered plans. Verify every old reference/output remains semantically reachable after canonical reserialization, then test cross-branch duplicate rejection with branches that declare identical keys in opposite orders.

No compiler/runtime edits or GPU deployment accompany this audit. Keep the boundary-whitespace cohort isolated; measure field order as a subsequent change. The proposed fixed order retains semantic JSON alternatives, not every possible byte serialization.

## Confirmed conditional serialization defect and narrow fix

Fresh CPU probing identified a stronger issue than optional-field attention: conditional branches used different field orders, so choosing a controller key could silently commit to a subset of controller values.

- M-eval-284: `tanker` branch started with required `hazmat_certificate_id`, whereas the other branches started with `vessel_type`. A `vessel_type`-first prefix therefore blocked `tanker`. Likewise `corroded` required `corrosion_report` before `hull_keel_condition`.
- M-eval-276: `raw` required `batch_trace_code` first; selecting the `pasteurization_status` key first left only `pasteurized`.

The original references were globally reachable in their branch-specific order; CPU replay accepted both. Reordering those same valid instances to put their controllers first yielded `document_masked`. Thus reference reachability alone did not test the intended model/generator handoff.

The narrow fix is implemented in typed pass `implementation/compiler/controller_order.ml`, invoked for present conditional continuations after lowering. It places the controller before its consequence fields consistently, traverses union/object-component continuations, remaps presence-dependency indices, and rebuilds counted-object completion tables. Absent-controller branches remain absent. No values, fields, branches, or feasibility alternatives are removed. This implements the dependency direction controller → consequences, without the broader declaration-order proposal above.

Validation: fresh production-policy M284/M276 references accepted with controller-first wires; generic present/absent optional-controller alternatives accepted; counted continuation cost regression passed; original G2 six accepted/two intentionally rejected unchanged. OCaml test suite passes. Sixty existing runtime/stream/presence/constructor tests and three focused controller-wire tests pass. No GPU deployment was performed by this agent.
