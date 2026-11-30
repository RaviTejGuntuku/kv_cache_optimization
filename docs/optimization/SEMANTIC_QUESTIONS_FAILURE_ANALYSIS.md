# Semantic-question failure analysis

Read-only audit of `experiments/results/20261129_original60_semantic_questions/`. The cohort has 58 schema-valid completions, two policy rejections, and no runtime errors; semantic outcomes are 30 pass, 25 fail, three review. This audit addresses selected failure mechanisms, not every failure or a causal model ablation. No code or GPU state was changed.

## 1. Dynamic maps: the model includes the map, then immediately finishes it

The native runtime decomposes an open map into a presence decision, a “finish object / add field” choice, then key/value questions. In the six Benchson cases below, **23 empty dynamic-object finish choices** return index 0. All have **zero blocked-argmax steps** and summed removed mass at most **1.07e-6**. This includes a few unrestricted `fieldsV1` objects and a source-empty map; it is not a count of 23 independently fixable errors.

| Task | Empty-object finish choices | Selected concrete missing facts | Summed removed mass at representative finish |
|---|---:|---|---:|
| B-kb_899_Normalized | 8 | first item's podFixed cpu=`150m`, memory=`256Mi`, ephemeral-storage=`1Gi`; nodeSelector and metadata maps | 7.44e-12, call 5, `/items/0/spec/overhead/podFixed` |
| B-kb_97_Normalized | 4 | matchLabels aggregation label, metadata app label and description | near zero, call 8, `/items/0/aggregationRule/clusterRoleSelectors/0/matchLabels` |
| B-kb_95_Normalized | 2 | annotation `example.com/created-by=admin` | 2.04e-8, call 14, `/items/0/metadata/annotations` |
| B-kb_159_Normalized | 2 | label `app=example-csi-driver`, description annotation | 1.34e-8, call 18, `/metadata/labels` |
| B-kb_859_Normalized | 3 | first item's app/environment labels; second item's role/scope labels | 1.08e-7, call 19, `/items/0/metadata/labels` |
| B-kb_1028_Normalized | 4 | environment label, created-by annotation, parameters type=`gp2`, encrypted=`true` | 8.67e-7, call 48, `/parameters` |

Example B-kb_899 calls 4→5: the model first selects **include** for `/items/0/spec/overhead/podFixed`, then selects **finish object** with no keys emitted. The second question is:

```text
Which supplied alternative best satisfies the request and source for this field?
Description: Choose whether the request requires another field in this object.
Path: /items/0/spec/overhead/podFixed
blocked_keys: []
0: finish object
1: add field
Answer: One supplied option index as a JSON integer.
```

The actual prompt also includes stable option IDs and a resolved-choice acknowledgement. Several nested-map questions expose `schema:true` rather than the resolved map's description/value type; the original source remains in conversation context. The generic “requires another field” wording and stop-first granularity are plausible contributors. The recorded model choice, not a mask exclusion, closes the map. Once it closes, the executor has no opportunity to ask for the source's key/value facts.

These six tasks have 32 failed fact checks in total; 27 concern map facts or a missing map. **That is an affected-fact count, not a predicted recovery count.** Other failures include selfLink, creationTimestamp, namespace, and array cardinality. B-kb_95 also omits an ancestor of matchLabels, so grouping the map alone does not necessarily reach it.

Historical per-case reports corroborate the representation issue: old ours also emits empty maps; historical plain/XGrammar populate many of the same maps. For example, historical XGrammar and plain both emit B-kb_97's aggregation label, app label and description, and B-kb_159's app/description maps. B-kb_859's old ours populated labels but the new cohort empties them. B-kb_1028's old ours produced `type=gp2, encrypted=null`; new ours empties parameters; plain supplies both source strings. Whole-task semantic scores still fail for these historical Benchson rows, so do not present their map success as overall semantic success. XGrammar/llguidance have unavailable rows for B-kb_899 and B-kb_1028.

## 2. M-eval-176: field name instead of value

Source explicitly supplies `Brighton-Valley-2026` twice. First call, `/loft_cohort`, asks:

```text
What value does the request and source support for this field?
{"decision":{"path":"/loft_cohort","restrictions":{"schema":{"minLength":0,"type":"string"},"source_schema":{"type":"string"}}},"kind":"value"}
Answer: The field value as JSON, without an enclosing field-name object.
```

The model emits `"loft_cohort"`. Its eight decoding steps remove mass totaling 1.0076; one step blocks the argmax with mass 0.9999993. The early field-name tokens are unblocked. This legacy scalar mask log records only blocked flags/mass, **not the blocked token's identity**, so “it wanted a colon” is an inference, not a captured fact. The schema permits the correct string; no value constraint requires the wrong name.

The same user turn retains the upstream instruction to output a full JSON object, followed by our local-value question. Even though the wrapper treats that original task as data, conflicting output-format instructions remain visible. This is consistent with response-frame confusion; a controlled prompt ablation is required to prove causation. Historical ours fails this field in all six cached/cold repetitions, while historical XGrammar/plain/llguidance pass all six.

Next prompt experiment: an explicit, reusable source-extraction stem naming the field separately from its answer (e.g. “Extract the value assigned to field loft_cohort in the source. Return only that value as a JSON string.”), with a neutral format example unrelated to task facts. Do not inject the answer or rewrite the benchmark source. Also distinguish semantic task intent from the original document-output instruction in the system contract.

## 3. M-eval-364: the missing sentinel is chosen despite source evidence

Call 7 `/odor_profile` returns `{"missing":true}` although the source says the mushrooms gave off a **mild anise scent**. The native local mask removes only **4.41e-6** total mass across six steps, with **zero blocked argmax steps**. The current optional-value question explicitly says to include source-supported information, but the model chooses missing. This is a model/interface semantic error, not a runtime constraint forcing omission. Old ours and all three historical baselines pass this case in six repetitions each.

A map extension will not fix this case. It needs a separately measured extraction/absence wording ablation, or a source-evidence protocol if adopted. A retry or silently substituting the reference is not a valid fix.

## 4. T03: a complex-array count becomes an irrevocable commitment

The source contains three users. The first request is `COUNT` at root, lowered to a generic value question with a description requesting the number of source-supported items and bounds 0–16. The model returns **16**. First-step mask removal is **0.996705**, with one blocked argmax step; later steps have negligible removal. The rejected token identity is not retained for this legacy count mask. We cannot distinguish “wanted to start the array” from another disallowed response from this log alone.

The runtime then executes the selected count faithfully: user_001, user_002, and fourteen copies of user_003. The configured maximum 16 did **not** automatically force 16; the model selected the legal maximum. This is count-interface failure followed by deterministic repetition, not timeout or budget exhaustion. Historical plain emits three users and passes; historical ours/XGrammar/llguidance fail the frozen semantic rubric in all six historical rows.

Simple scalar-list grouping intentionally does not cover this array of records. A future bounded list-of-independent-records question could avoid the separate count, but must be a separately declared local grouping rule. Do not quietly broaden the entire document into one grammar.

## 5. Recommended next implementation: a local scalar-map question

The strongest directly supported next fix is **atomic dictionary extraction**, not another generic stop/continue prompt:

```text
What is the complete mapping of source-supported keys to values for this field?
Field: /parameters
Restrictions: string keys; values are string or null; declared key/count/byte limits.
Answer: One JSON object containing the complete mapping. Use {} only if the
source supports an empty mapping. Do not return a key count or include its parent field.
```

Conservative grouping rule: a dictionary object whose key domains are already compiled and whose value constructors are independent scalars/nullable scalars; no nested objects/arrays, conditional cross-key dependencies, or overlapping unresolved key constraints. Static references may resolve to such a domain. Start with the actual uniform `additionalProperties` maps: labels, annotations, matchLabels, nodeSelector, and parameters. `podFixed` requires checking the referenced Quantity constructor; `fieldsV1` is unrestricted structured JSON and is **not** covered merely because it happened to be empty.

This is compatible with existing local masks: use the already-supported object/dictionary constructor frontier, canonical key codec and duplicate-key exclusions, property-count bounds, scalar domains and completion reservations. Prepare its local tables ahead of time; runtime interprets only this field's map. No SAT, no enumeration of all dictionaries, no whole-document masking, no new schema rejection, and no retries are needed. Runtime cost scales with emitted entries plus mask work; open-key vocabulary scans remain an independently measured performance concern.

**Missing-sentinel collision must be handled explicitly.** An arbitrary scalar-valued map can legally be `{"missing":true}`. Therefore the existing optional-scalar sentinel cannot be reused unmodified. Options: use a tagged optional-map envelope (`{"present":false}` or `{"present":true,"value":{...}}`) with an exact local response grammar; or first retain the existing presence decision and replace only map contents with one MAP_VALUE question. The latter directly addresses the observed include→empty-map sequence but still leaves an omission decision. A string-only map excludes the boolean sentinel today, but the general API must not depend silently on that accident.

Acceptance tests before GPU: real six-task source-reference map reachability, escaped/Unicode key identity and duplicate rejection, nullable values distinct from absence, empty-vs-missing, count/byte-limit suffix reservation, and adversarial completion. Then run a separate cohort with unchanged prompts elsewhere and frozen source tasks. Recovery is a hypothesis to measure, not guaranteed by these traces.

## Evidence locations

- Current raw records: `experiments/results/20261129_original60_semantic_questions/evaluations/<task>.json`; inspect `calls[i].hole`, `.text`, `.conversation_messages`, `.mask_metrics`.
- Matched current/historical outputs and six-row historical sensitivity: `experiments/results/20261129_original60_semantic_questions/report/tasks/<task>.json`.
- Native decomposition: `implementation/runtime/main.cpp` object additional-field loop, dictionary loop and array COUNT paths.
- Current atomic grouping boundary: `implementation/runtime/local_answer.hpp` (`scalar`, `list`); it intentionally excludes maps/record arrays.
