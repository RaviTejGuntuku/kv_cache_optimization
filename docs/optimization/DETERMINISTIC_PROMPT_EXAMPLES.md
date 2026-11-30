# Deterministic prompt interfaces: M-eval-284

Design discussion only; no new runtime implementation or model evaluation. The
answers below illustrate the source-supported execution, not measured outputs.
Raw evidence: experiments/results/20261129_original60_json_stream/evaluations/M-eval-284.json.

## Measured behavior today

The tested json_stream variant supplies the original task/source/schema once and
opens one assistant JSON continuation. The runtime injects deterministic bytes;
the model samples the next token under a whole-document frontier mask. It does NOT
ask a distinct question per hole. The older questions interface remains in code.

Actual output: {"vessel_type":"cargo","hull_keel_condition":"good","inspection_id":"MSI-TRX-0247","vessel_imo":"9345678"}.
Source explicitly says tanker and corroded. At the vessel value, the preferred
token 'tank' was blocked; at the hull value, 'cor' was blocked. A tanker branch
expected its certificate key first, whereas other branches expected vessel_type
first. Choosing a key therefore selected a branch before choosing its controller.
Compiler93713b37a corrects controller ordering locally, but was not GPU-tested.

## Inputs and deterministic lowering

Use the original complete source and schema, unchanged, in initial context. Their
relevant facts are tanker, corroded, certificate HZ-9KM4P, and anode loss42.5.
Reference answers are never inputs to prompt generation.

1. Compiler emits typed finite-choice/value/presence decisions after schema
   normalization and supported feasibility analysis. Keywords themselves are not
   questions: allOf is conjunction; conditionals become deterministic consequences.
2. Decision IDs are JSON instance pointers. Options use original enum order with
   stable IDs; narrowed domains retain IDs rather than renumbering.
3. Schedule controller dependencies first; ties use original declaration order.
   A selected answer must not be invalidated by subsequent structural scheduling.
4. Render fixed templates below using paths, original descriptions (if any),
   feasible options, and exact effective restrictions. No model writes questions.
5. Runtime maps answers into a typed instance, evaluates compiled consequences,
   and serializes keys/punctuation. Answers can select or fill data, not bypass
   schema checks. Existing explicit failure channel handles missing evidence.

Initial wrapper for both candidates:
```
The engine constructs the JSON document. Use the supplied source to answer only
this turn's question. Do not generate the complete document. The schema is
reference material. Report missing evidence through the failure channel rather
than inventing a value.
Task/source: <original task and complete source, once>
Reference schema: <original schema, once; do not duplicate an embedded copy>
```
Exact transport for the existing failure channel remains an implementation choice;
these success examples do not remove it. Subsequent messages retain context and
resolved answers without repeating the source or prior reasoning.

## A: one explicit semantic decision per turn

Fixed template: `Select the source-supported value for {path}.`
```
Select the source-supported value for /vessel_type.
0: "cargo"
1: "sail"
2: "tanker"
3: "research"
Answer: one option index.
```
Illustrative answer: `2`. Runtime resolves /vessel_type="tanker" and activates the
certificate requirement. It never asks whether the then-clause should apply.

```
Resolved: /vessel_type = "tanker".
Select the source-supported value for /hull_keel_condition.
0: "good"
1: "worn"
2: "corroded"
3: "fractured"
Answer: one option index.
```
Illustrative answer: `2`. Runtime activates corrosion_report for corroded. This is
computed from the complete normalized schema, including its anyOf, not from one
selected syntactic subschema. Other enum cases retain their own exact semantics.

Fixed template: `Provide the source-supported value for {path}.`
```
Resolved: /hull_keel_condition = "corroded".
Provide the source-supported value for /hazmat_certificate_id.
Restrictions: JSON string; pattern ^HZ-[A-Z0-9]{5}$.
Answer: one JSON string.
```
Illustrative answer: `"HZ-9KM4P"`. The generator handles the property key; local
value enforcement covers only this string. No partial HZ- prefix is injected.
Remaining scalar/presence decisions use the same templates. Presence template:
`Does the source supply a requested value for {path}?` with stable include/omit
options only when both are schema-feasible. Forced presence produces no question.
A missing required value yields explicit failure, not a fabricated witness.

## B: deterministic batches of independent decisions

Batch only ready finite decisions whose complete option product is certified
feasible under the supported plan. Same-parent scope and declaration order define
membership/order; no free-form model clustering. Otherwise use interface A.
For M284, vessel/hull categories can be jointly chosen: every pair has a feasible
schema completion, although source evidence for dependent fields can still be missing.

Fixed template: `Select one source-supported option for each field. Return the
indices in the listed order.`
```
Select one source-supported option for each field.
/vessel_type: 0="cargo", 1="sail", 2="tanker", 3="research"
/hull_keel_condition: 0="good", 1="worn", 2="corroded", 3="fractured"
Answer: [vessel_type_index, hull_keel_condition_index].
```
Illustrative answer: `[2,2]`. Same deterministic consequences as A. This avoids
listing16 joint combinations and exposes no JSON field-order branch choices.

A separate optional batching rule groups simultaneously ready, independently
constructible scalar fields by declaration-order traversal. For example the
certificate and anode-loss holes can be rendered together when both are ready:
```
Provide source-supported values in the listed order.
0: /hazmat_certificate_id — string, pattern ^HZ-[A-Z0-9]{5}$
1: /corrosion_report/anode_loss_pct — number, 0 <= value <= 100
Answer: [certificate_value, anode_loss_value].
```
Illustrative answer: `["HZ-9KM4P",42.5]`. This is a representative two-hole excerpt;
full M284 also has inspection ID, IMO, and additional source-backed fields, all
scheduled by the same rules. Batching handles response syntax/slot types locally;
it does not ask the model to emit the complete schema-shaped object.

## What these examples do not claim

Numbered answers still need a small answer-domain mechanism for guaranteed legal
selection. A prompt alone cannot guarantee a valid response. Grouped prompts may
improve coherence or introduce positional mistakes: this needs measurement on the
same original60. Correct questions and preserved alternatives do not prove factual
accuracy. Arbitrary strings cannot be exhaustively presented as option menus.
