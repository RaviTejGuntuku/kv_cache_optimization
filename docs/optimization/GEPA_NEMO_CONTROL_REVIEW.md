# Nemo NF4 control: source-grounded semantic review

All 12 completed documents conform to their schemas. Frozen automatic scoring gives **3 passes / 9 failures**; source review gives **4 passes / 8 failures**. The only changed verdict is M-eval-262: its four mitigation items faithfully split a compound source action. This is a scoring correction, not an engine improvement.

Evidence: `experiments/results/20261130_prompt_gepa/screen-nemo-hidden-control/source_review.json`. Each decision binds the original input, schema and exact output hashes, raw artifact hash, unchanged automatic result and literal source quotations. All 12 outputs were reviewed, not just a preferred configuration. Raw results and scorer are unchanged.

| Task | Reviewed result | Source-grounded finding |
|---|---|---|
| M-eval-140 | Fail | Omits measured keel bonding resistance 2.7 ohm. |
| S03 | Pass | Dive facts preserved, including required stop duration. |
| M-eval-176 | Fail | Omits explicitly requested middle-distance wing profile. |
| M-eval-052 | Pass | Measurements and markers preserved; numeric spelling is immaterial. |
| M-eval-262 | Pass; automatic fail | Separating waterbar installation and recontouring gives four faithful actions instead of reference's three; the schema permits this. |
| M-eval-253 | Pass | Precision mode, STMR and smoke-ring measurement preserved. |
| M-eval-286 | Fail | Herbal becomes black, juice becomes sucrose, unsupported sweetener mass 1 g added. |
| T17 | Fail | Omits supplied literal `required` data field and second sample's explicit null notes. |
| T03 | Fail | Omits user_001's admin role. |
| B-kb_159_Normalized | Fail | Changes driver identifier and omits explicit metadata/flags; invents a driver field. An alternative annotation key alone is acceptable because the source does not specify the key. |
| B-kb_899_Normalized | Fail | Missing metadata/toleration facts; wrong toleration effect and unsupported copied overhead/additional fields. Hyphen normalization alone is harmless. |
| B-kb_1095_Normalized | Fail | Timeout becomes 30 instead of 10; omits multiple explicit endpoint, selector, resource and policy facts. |

## Two concrete decision traces

**M-eval-140, call index 7:** the native question targets `/keel_bonding_resistance_ohm`, asks for a source-supported optional value, and states a number at least 0.1. Source says “keel bonding resistance measured 2.7 ohm”. Actual answer is `{"missing":true}</s>`, finishing at EOS. This is an incorrect omission decision, not a deadline or JSON failure. The allowed omission sentinel is not evidence that the source lacks the value.

**M-eval-286, calls 0–1:** the first choice targets `/tea_varietal`; the model answers option 1, acknowledged as `present: true; value: "black"`. The next branch choice answers option 0 and the final document uses sucrose, subsequently requiring a mass value. The source explicitly says “We used an herbal tea base” and “For sweetening we added pressed apple-pear juice”. The trace therefore establishes incorrect semantic choices; valid downstream structure does not make those choices factual. This audit does not prove whether prompt design, model, quantization or their interaction caused them.

## Separate Qwen pilot diagnostic: M-eval-219

This case is **not part of the 12 Nemo counts**. Its frozen scorer returns `unscored` because `/notes_ref` requires prose review. Source says “Field notes reference C12.”; generated notes contain `C12”` followed by **511 literal `</think>` strings**. Call index 29 is an OPTIONAL_VALUE question with minimum string length 10; it finishes at EOS. The full source sentence already meets that length requirement. The generated string is a **semantic failure**, not a valid paraphrase and not an unscored positive. Its exact hashes and untouched automatic result are recorded separately in the review JSON.

## Interpretation limits

This is one control run with Nemo NF4, reasoning off, hidden-schema question prompts and mask mode 2. No matched same-model baseline is available here, so these results cannot establish model causation, quantization causation, or an advantage/disadvantage over whole-document decoding. Schema conformance and source fidelity remain separate outcomes. No retries, raw edits or optimistic reinterpretation of factual omissions were used in this review.
