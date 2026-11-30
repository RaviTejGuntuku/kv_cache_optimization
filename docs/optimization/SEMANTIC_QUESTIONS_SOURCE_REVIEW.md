# Semantic questions: source review of eight ambiguous cases

Scope: corrected `experiments/results/20261129_original60_semantic_questions`, not the stopped instrumentation pilot. Reviewed current outputs and historical repetition2/resident representatives from the same eight task payloads. Payloads were copied to a local snapshot before inspection; exact hashes below bind these recommendations. This document changes **no scores, adjudication files, or raw results**.

Criterion: semantic correctness is source-answer agreement independently of schema conformance. Allow supported paraphrases, harmless presentation differences, and different grouping when the task leaves grouping open. Preserve explicitly supplied identifiers. Do not let a reference add a requirement absent from the request; equally, do not let a permissive schema excuse invented content or changed field meaning. Every field in the eight current documents was inspected against source/reference, not only the flagged mismatch.

## Recommended current decisions

| Task | Recommendation | Source and schema evidence | Why |
|---|---|---|---|
| **M219** | **Fail** | Source ends “Field notes reference C12.” `notes_ref` is a string with minLength10. | Most facts, including all fossils/dates/methods, are now correct. But notes contain `C12” (from the text) – the field value as JSON, without an enclosing field-name object. However, the exact value from the text is `. This is leaked instruction/reasoning text and an unfinished sentence, not a source-supported paraphrase. C12 alone would be semantically right despite failing minLength; a supported expansion such as the reference sentence satisfies both. |
| **M272** | **Pass** | Source explicitly says “flyback chronograph function” and “subsidiary small-seconds register”. `complications` permits arbitrary unique strings, not a fixed vocabulary. | Current values reproduce those phrases more precisely than reference `chronograph`/`small seconds`. Other facts match: Valjoux72, gold, patina38,18K, photograph ID. No extra date/moonphase was invented. |
| **M262** | **Pass** | Source says “installing waterbars and recontouring each skid trail to prevent erosion,” alongside dry-window work and subsoiling. Array has arbitrary string items and minItems0; task supplies no required action count/grouping. | Four strings split the waterbar/recontouring compound action into two. All source actions remain, without filler or invented measures. Seven skid trails is correctly kept as a separate numeric fact. Reference count3 is not authoritative. |
| **B-kb_831** | **Fail** | Source specifies type **Utilization**, average utilization **75 percent**. Schema descriptions distinguish `averageUtilization` (percentage) from `value` (quantity), and say “Only one target type should be set.” | `name=cpu`, type and averageUtilization are correct. Extra `value:"75%"` adds a different target-value representation, despite the declared utilization target. This is not merely harmless repetition of a fact into an untyped notes field. The normalized schema may accept it, but its documented field semantics and source do not request a second target quantity. No external Kubernetes rules are needed for this conclusion. |
| **M462** | **Pass** | Source identifies the accession as a “traditional landrace”; collectorRLJ and all numeric/registry facts match. Arbitrary `required` string has minLength1 and no semantic description. | `required:"landrace"` is source-supported; reference documentation wording is not uniquely mandated for this unexplained property. This matches prior user/agent adjudications for the same content in baseline outputs. This does **not** authorize changing well-described identifier fields elsewhere. |
| **T11** | **Pass** | Source explicitly identifies coupe **042581** and says “include in harvest_plan_id and boundary_ref as appropriate”; only harvest_plan_id has an FTH pattern. It explicitly requests “reasonable integer class breakpoints” between observed min10/max60. | boundary_ref042581 preserves the actual supplied identifier; **CPE-** appears only in the reference, not source/schema. Classes10,15,…60 are an allowed choice spanning the stated range. Coordinates, area, slope and harvest method match. This is not forgiving a dropped source identifier prefix. |
| **M179** | **Pass** | Source says “Coupe A-47”; `coupe_designation` is unconstrained prose string, without a code-only description/pattern. | “Coupe A-47” names the same coupe and preserves A-47 exactly; adding its explicitly supplied noun is harmless designation text. All three unit IDs/volumes, shelterwood and restriction=true match. This differs from replacing or truncating an explicit structured ID. |
| **T06** | **Pass for semantics; retain formatting defect** | Source quotes the entire lineage as “Lactococcus lactis subsp. cremoris - Alpine strain CL-17”. Field is an unconstrained string; no exact wire/code-only instruction. | Output retains the complete lineage and CL-17 but includes an extra pair of quotation marks inside the JSON string. This is double quotation/serialization noise, not a different organism or lineage. Other facts match. Record this separately as formatting precision; do not use this exception to alter characters within a declared identifier. |

The three current `needs_review` records are M219, B-kb_831 and M462; recommendations above resolve them to fail, fail and pass respectively. These recommendations are not yet applied to the report.

## Symmetric historical review

Apply the same criterion to each historical representative, not just new ours. `Unavailable` means no document and receives no factual pass/fail.

| Task | Old ours | XGrammar | Unconstrained | llguidance | Symmetry rationale |
|---|---|---|---|---|---|
| M219 | Fail | Pass | Pass | Unavailable | Old ours substitutes argon-argon for source radiocarbon. The baseline note reference C12 (or supported fuller phrasing) is semantically correct even if too short for schema minLength. Current instruction-contaminated notes are materially different. |
| M272 | Unavailable | **Pass recommended** | **Pass recommended** | Unavailable | Both baseline outputs say flyback chronograph and `subsidary small-seconds register` (minor spelling error). Source supports both. They include hallmark_image_id but omit karat_mark; the task explicitly permits **either or both**, so this omission is permitted. Upgrade both alongside current ours, not only our paraphrase. |
| M262 | Fail | Pass | Pass | Unavailable | Old ours emits three supported measures plus **four empty filler strings**, unlike current legitimate splitting. Controls group the compound measure into one item; both grouping styles preserve the source. |
| B-kb_831 | Pass | Unavailable | Pass | Unavailable | Available controls include only cpu/Utilization/averageUtilization75, with no extra target quantity. |
| M462 | Pass | Pass | Pass | Pass | Old ours says `required:"full notes"`, explicitly supported by source “cataloged with full notes”; controls say landrace. Neither property has a unique documented meaning requiring reference wording. |
| T11 | **Fail retained** | Pass | Pass | Pass | Old ours classes10,15,…35 stop far short of source max60. Current and all three controls span10…60. The source permits reasonable steps, not dropping the upper half of the stated range. All versions' boundary_ref042581 is acceptable. |
| M179 | **Pass recommended** | Pass | Pass | Pass | Old ours says ` Coupe A-47` and volume310.0000000000001. Leading space/noun do not change the named coupe; numeric difference is within the already adopted numeric tolerance. Same semantic criterion as new output. |
| T06 | Pass | Pass | Pass | Unavailable | Available controls use identical lineage without doubled quotes. Current formatting noise is tracked explicitly, without pretending the raw strings are identical. |

## Limits of these decisions

These are source audits of specific outputs, not general-purpose string normalization. In particular, do not remove prefixes from source-specified codes, silently strip arbitrary string content, equate distinct enum labels, or accept unsupported list additions. M219 and B-kb_831 show why an output containing the right fact somewhere is not automatically semantically correct.

All recommendations should be recorded with **agent source audit** provenance and the exact output hash if adopted. Preserve automatic diagnostics so readers can distinguish reference-exactness checks from source review. No human adjudication is claimed here.

## Exact inspected output identities

Hash convention: SHA-256 of `json.dumps(raw_output, ensure_ascii=False, sort_keys=True)`, matching the report/adjudication layer. Original output formatting is therefore part of the hash. Null entries denote absent documents.

| Task | Cohort / system | Output SHA-256 |
|---|---|---|
| M-eval-219 | current / ours | `20ad1b85bc2e0f3dbb5f0d0b74f2bac40fb09115a96438f3a3c8eea6c2493acf` |
| M-eval-219 | historical / llguidance | `no document` |
| M-eval-219 | historical / ours | `4b809d84d9867ef4b879e6dcb97ffcefbf43cdb7ba0f2709e717383137b65f17` |
| M-eval-219 | historical / unconstrained | `5f13cc630ac3f8ad36fb7a868e2035a5873d99d3b826d1de0676fa3e2c16250b` |
| M-eval-219 | historical / xgrammar_ordered | `41b269ea41763ee744ddbee77eeff442fa750733e7b03c69e70f9c5d706cb2b7` |
| M-eval-272 | current / ours | `f6f26753d1be603b6101ab3b209ac2030b2967c33d8a1b50e3ebeb47d5336c4f` |
| M-eval-272 | historical / llguidance | `no document` |
| M-eval-272 | historical / ours | `no document` |
| M-eval-272 | historical / unconstrained | `942cf4d28011e5eadebc9d9e3f680e8091fe9e8beecdd835b8dd55b008dcbebb` |
| M-eval-272 | historical / xgrammar_ordered | `942cf4d28011e5eadebc9d9e3f680e8091fe9e8beecdd835b8dd55b008dcbebb` |
| M-eval-262 | current / ours | `017ffd5e568bd69638d177168d67b7c92c738f87487c543010603a5f5b566e23` |
| M-eval-262 | historical / llguidance | `no document` |
| M-eval-262 | historical / ours | `2f656ddae558c1ff2c42a6921baad876c5c985c1a781b26e7c421faa11e989e4` |
| M-eval-262 | historical / unconstrained | `6f96518e052d9e0ecf5b09d4374ba475b4ec48ebbcd09ada00daf1233e932548` |
| M-eval-262 | historical / xgrammar_ordered | `6f96518e052d9e0ecf5b09d4374ba475b4ec48ebbcd09ada00daf1233e932548` |
| B-kb_831_Normalized | current / ours | `6d2664c9e948306f71f4fa5d1c32de934d8be06e80196ae264bf6034014b52ec` |
| B-kb_831_Normalized | historical / llguidance | `no document` |
| B-kb_831_Normalized | historical / ours | `8bef66ebb7e38399a8215598a977cb2bd54cb2f5526715353e1ed8599ba914fe` |
| B-kb_831_Normalized | historical / unconstrained | `e271c83570335c0718da382367313e1ebd636a69b6f73a1bf247d082af4d72b7` |
| B-kb_831_Normalized | historical / xgrammar_ordered | `no document` |
| M-eval-462 | current / ours | `146798dfc5b88ad030309e7416cfae2f0f8c74ea07603b423329992da4029107` |
| M-eval-462 | historical / llguidance | `e8af5ba7d5076b0fcabfbe0e7dad08a344fd1f1556f1a3c6fb53966d98cb4f32` |
| M-eval-462 | historical / ours | `c9dfdc5cdde3b53f1a883e722d0ee86d5f323c31bc05ee07136c734c81513753` |
| M-eval-462 | historical / unconstrained | `e8af5ba7d5076b0fcabfbe0e7dad08a344fd1f1556f1a3c6fb53966d98cb4f32` |
| M-eval-462 | historical / xgrammar_ordered | `e8af5ba7d5076b0fcabfbe0e7dad08a344fd1f1556f1a3c6fb53966d98cb4f32` |
| T11 | current / ours | `479edb1dffa3ac73ec708b81962a3b82d977d6c1ea8dfe63bf26749fb6892ec4` |
| T11 | historical / llguidance | `ff81df034824a2069e16c18d1e735f47d7628b7d4db1cca4aa60d669aaababa2` |
| T11 | historical / ours | `b22cef9b1fdbcec4917c7c28ac60e80285e84cf450ab17294482cfef115a16f8` |
| T11 | historical / unconstrained | `ff81df034824a2069e16c18d1e735f47d7628b7d4db1cca4aa60d669aaababa2` |
| T11 | historical / xgrammar_ordered | `ff81df034824a2069e16c18d1e735f47d7628b7d4db1cca4aa60d669aaababa2` |
| M-eval-179 | current / ours | `94e9d3a93df2f49a977e6b6de82a0a4aefb0b704c761db49a7ac590a8f01c20f` |
| M-eval-179 | historical / llguidance | `cf07eb8526b08595b9d0cf2320e48b427c359d39ccbf08b138ce8c1289aff3d3` |
| M-eval-179 | historical / ours | `41d52816b3b9168bbc40a532af76a519cb8199d0bfee3bd33aa1b067a586e3e5` |
| M-eval-179 | historical / unconstrained | `cf07eb8526b08595b9d0cf2320e48b427c359d39ccbf08b138ce8c1289aff3d3` |
| M-eval-179 | historical / xgrammar_ordered | `cf07eb8526b08595b9d0cf2320e48b427c359d39ccbf08b138ce8c1289aff3d3` |
| T06 | current / ours | `b68bd61d595b9f945bedc3563e357ee4218c9410c6d474eebab07a8840aabb70` |
| T06 | historical / llguidance | `no document` |
| T06 | historical / ours | `b8954dd6741b206c4443e46fe9479abba0612bc2063f9f031840d3779d414bfc` |
| T06 | historical / unconstrained | `bb2b8a7a01c347c0f666821322bc431f7f11153e3cce542be10ddeeed8864d0e` |
| T06 | historical / xgrammar_ordered | `bb2b8a7a01c347c0f666821322bc431f7f11153e3cce542be10ddeeed8864d0e` |
