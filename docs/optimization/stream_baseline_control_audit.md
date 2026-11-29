# Continuous JSON stream: baseline-control semantic audit

Snapshot: **24 locally synced evaluations**, audited November 29, 2026. Raw root: `experiments/results/20261129_original60_json_stream`. Historical controls: `20261129_targeted60_l40s`, repetition 2 / resident. Same task/source/schema/model identities were verified by `optimization_semantic_report.py`. No GPU access, scorer modifications, adjudication changes, or timing comparisons were made.

## What the matched results establish

| Measure | Current stream, 24 completed task records |
|---|---:|
| Schema-conforming document | 23 |
| Expected policy rejection | 1 (T20) |
| Automated/adjudicated semantic pass | 11 |
| Semantic fail | 10 |
| Needs source review | 2 |
| No document | 1 |

Against old ours on these same IDs: **3 repaired, 7 regressed, 2 persistent failures, 8 stable passes, 4 not comparable**. The latter four are two review cases plus two historical rejections; these are not factual failures. Old ours had 17 semantic passes, 5 failures, and 2 unavailable documents in this subset.

Repairs: **M176, M179, M418**. Regressions: **M140, M277, M358, M368, M446, M462, M467**. Persistent failures: **M434, T09**. M293 is newly generated/schema-valid after historical rejection but semantically fails. All ten currently failing tasks have both historical unconstrained and XGrammar outputs adjudicated as semantically passing. This is useful diagnostic evidence, not proof that one execution or a baseline is an oracle.

## Failures with concrete controls

Step numbers below are zero-based entries in `calls[0].mask_metrics.per_step`. Forced spans are in `calls[0].forced_spans`. Token strings were decoded locally using the exact cached Qwen3-8B tokenizer revision `b968826d9c46dd6066d109eabc6255188de91218`.

| Task | Source and correct baseline result | Current output discrepancy | Trace evidence / interpretation |
|---|---|---|---|
| M277 | Compartment **RM12**; both controls include it | Omits `compartment_id` | Generator supplies required fields before this optional field. Last sampled token is `}}`, argmax unblocked, removed mass approximately zero. Missing optional fact is real; no evidence that a mask blocked the correct next key. |
| M293 | Keel depth **12.5**, berth **BDK-A7X4**; both controls reproduce them | Omits depth; emits **BDK-7X4** | Runtime inserts `BDK-`; step13 then samples `7`, also unblocked argmax (removed mass 0.0000243). Wrong suffix is already preferred at this altered prefix. This resembles the partial-scalar handoff being investigated for M140; not evidence of an absent source. |
| M358 | **12** replacement panes, patina applied **true**, priority **3**; both controls include all | Omits all three | After forced `mouth-blown` string completion, step10 argmax is ` ,"`; mask rejects it (removed mass **0.688**) and sample is `}`. This directly supports a whitespace/token-boundary restriction causing premature close in this execution. |
| M368 | Passage **CAV-BX-207**, silt **2.3**; both controls include both | **CAV-BA-207**, no silt | At forced prefix `CAV-`, step0 argmax/sample is `BA`, allowed; removed mass **0.086**. Wrong identifier is not caused by rejecting its sampled token. Optional silt is also omitted. Partial-scalar insertion is a plausible cause, not proven counterfactually. |
| M446 | Mature bird, moult index **0.8**; both controls include both | `type:null`, no moult index | At `"type":`, step40 argmax is ` "`; mask blocks it, removed mass **0.972**, then sample is `null`. Strong direct evidence for whitespace restriction redirecting a string choice into null. |
| M462 | Collector **RLJ**; both controls include initials | Omits `collector_initials`, also arbitrary `required` field | Final `}` is unblocked argmax (mass **0.132** removed elsewhere). Omission remains a source-fact failure independently of the ambiguous `required` field; see rubric caveat below. |
| M467 | Harvest explicitly **selective**; both controls emit it | `harvest_type:null` | Step8 argmax/sample is `null`, **unblocked**, removed mass **0.028**. Whitespace blocking does not explain this particular decision. Need controlled replay after prefix/formatting repair, rather than asserting one mechanism explains every null. |
| T09 | **Three** cut units, with retention/slopes; both controls reproduce all | One unit, missing its optional detail and block metadata | At item step18 model chooses `unit`; canonical sorted-key order places optional `retention_type`/`slopes` before `unit_area_ha`. That choice skips them. After `CU-01`, runtime consequently forces `"}`. Step26 samples `],"` (unblocked argmax, mass **0.0037**) and ends the array after one item. Two distinct decisions: optional-key skipping and early collection termination. |

M140 (incorrect inspector suffix and omitted keel resistance) and M434 (null instead of string `42`) are already assigned to the runtime investigation; no duplicate fixes are proposed here.

### What is proven versus hypothesized

**Proven:** the source is present in the raw initial messages; successful baseline documents contain the missing facts. Current documents are schema-valid yet omit optional facts. M358/M446 explicitly lose preferred whitespace-bearing tokens at the decisive boundary. M467/T09 also contain wrong unblocked argmax decisions. Therefore “every failure is caused by the mask” is not supported.

**Hypothesis:** forcing property order and scalar prefixes changes the context in which semantic choices are made, and encourages stopping after schema-required information. This is testable by replaying the same tasks with the corrected interface. Current results cannot separate prompt, tokenization, changed model context, and sampling effects causally.

**T09 clarification:** `implementation/compiler/canonical_plan.ml` sorts object slots lexically and preserves optional alternatives. The forced close after `CU-01` alone does **not** prove the compiler discarded optional alternatives: the model had already selected a later key. Do not repair this by making optional fields schema-required or silently altering the schema. The question is how to let the model choose a source-complete record under this serialization policy.

## Two source-review cases: recommendations, not score edits

| Task | Flag | Source-grounded assessment |
|---|---|---|
| M076 | `coating_integrity:"compromised"` is shorter than reference prose | Source explicitly says “compromised coating integrity,” then details blistering, scratches, and paint lift. Every other extracted fact matches. **Recommend semantic pass under a status-summary criterion**; if exhaustive prose detail is required, apply that criterion uniformly to controls. This is supported compression, not a fabricated condition. |
| M319 | Added `edibility_notes` absent from reference | Output says caution for consumption pending lab confirmation and recording the assay value. This closely reproduces an actual source sentence. **Recommend semantic pass**: extra schema-allowed, source-supported content is not an error merely because the reference omitted it. |

The report still displays both as `needs_review`. No historical human decision was copied to these changed outputs. Any eventual decision must be stored against the new output hash.

### M462 rubric caveat

The reference fills property `required` with “photograph and GPS coordinates included”; historical controls fill it with `landrace`. The schema only calls this an arbitrary nonempty string, without a description. Existing adjudications explicitly accept source-supported `landrace`, including the user's XGrammar decision. This audit preserves those decisions and does not declare that field uniquely wrong. Current omission of **collector_initials=RLJ** is independently unambiguous.

## Next controlled checks

1. Apply general whitespace/complete-scalar fixes already assigned; retain this cohort unchanged.
2. Replay a small set covering **M358/M446** (blocked preferred whitespace), **M467** (unblocked null), and **T09/M277** (optional facts and collection completion). Do not count a replay as another independent task.
3. Check whether scalar repairs also recover **M293/M368** identifiers. Inspect raw argmax/mask traces before claiming causality.
4. If optional omissions persist, compare a source-faithful serialization/order interface on unchanged schemas. Validation alone cannot detect this issue; the semantic rubric and successful controls are necessary.

No conclusion about the full 60-task cohort follows from these 24 records. Remaining 36 were pending in this snapshot.

## Snapshot output identities

These hashes bind this audit to the exact inspected outputs; later results do not replace them. Hash convention matches the report/adjudication layer.

| Task | Output SHA-256 |
|---|---|
| B-generate_calendar_event_ede388c2 | `611fc32858c19bcdd792b5d7ace0b5620dcbb59fe85aadbc06bff9fe12e7cbdf` |
| B-kb_451_Normalized | `620b1ccd9e184af90e2e3d83dfac1c10de03ce98b926215dde781d5d7b10faee` |
| B-kb_831_Normalized | `d6365a8c4cd1c0841433a36f8ea67ef537e2fe8d3c02785c83e39847f182b98e` |
| B-kb_899_Normalized | `037327f3cfcbcc693da65dc78e2bf77f3cfb6051e7569bb27666ed58415374a3` |
| B-sp_266_Normalized | `eb92e9f7a3eaf51cb221cb150d090066bac26b2c46470464bb21d700d8706f13` |
| M-eval-042 | `088d1d330579750b34105fe7bbfe808f3e466526b23181a9b08faebfdeb6466e` |
| M-eval-052 | `bb11c202e612d0cd5d4490a30a3a7e94129c9a9bcaab5fc3f5b0959b43ca2394` |
| M-eval-076 | `9870ec2be57e2e50eef2cbd96575d3eaf9309dbeaae5621cbd063cd0de1ee12d` |
| M-eval-086 | `76236fb57964aa07f4c0591aeeee9544be797d67598922bab887219057287e6a` |
| M-eval-088 | `c6c9e3e697a46871f9e225343041e235ab9708561e555a9240fed93eb4c307f6` |
| M-eval-140 | `c0aaee16cd9f3b96bdccc2170e1641303c924c952cb51e9d6c59bb0e47e345d6` |
| M-eval-176 | `cc21bc7f0f0e618ae301e9a1a275ef6af7f7bc8920964b4c7d3e088556dff79e` |
| M-eval-179 | `2f45d088eb83ff664c4f62a4e66090bdd3b29f64ed2b2aeb2e456ecb0b714967` |
| M-eval-277 | `21b5a3059515d5a8becf6cdfbc29ef8817b96095534e5d016a0ccce9f6d8d30a` |
| M-eval-290 | `b5740f9c6f7b1b9985991d5de4a0a919936fcdd98579cd11845da531e0422787` |
| M-eval-293 | `8d0773172c39f9035e82026948f02f976edc59c8e1947be26926a80c802d4652` |
| M-eval-319 | `e63d645867dc8fcf20f54c2adc6d465927a28ac912aee8fca267fe1d1da1412e` |
| M-eval-358 | `19703651cb18cc70b1ce54202402b77c19a7ca73f35a00263676751e9d23b0d1` |
| M-eval-364 | `f46987063acd49751e289fe52b612f3ce1bf9c63a14b5ff18b50bd76e7ec9a8b` |
| M-eval-368 | `d9941f58a8d326807911f7f4570509b1621a3c0025d68cabc23ad0aa0e7be59f` |
| M-eval-418 | `0993f9aa09c298d6317264c63387957bd9a2113165165639bae60641b5097a22` |
| M-eval-434 | `4c060ddc007c27b85f5526b6180efd31350baec824bbc39c2611f4f53290cc40` |
| M-eval-446 | `4c528c9716ad6e1c38a324a50563602f6b4cb7254d569ba5a52879999c13c386` |
| M-eval-462 | `21b86e24728ce106e45cd2dc4afe4756200cb65e31e8f3e0024697be9dddfe89` |
| M-eval-467 | `4c8cce89fd18e1946d298494854ee8f0240996e82d834731361a75e6a1bc6cc2` |
| S03 | `e8bb37b3212221fac11343e408a5c740d52c9dc2f1dd6a12c2436b3d8fd3a90d` |
| T06 | `b8954dd6741b206c4443e46fe9479abba0612bc2063f9f031840d3779d414bfc` |
| T09 | `d1d747c0e9a9a690def9a2c17020f8d48276adeaee3e1267290b60b5088976e6` |
| T12 | `707899d40cffdf02298fda55e2cc89ea42aa3d4ff5870d7d5f7b2bb2c38b3b84` |
| T20 | `no output` |
