# Remaining original60 stream failures: frozen source audit

This audit covers **33 additional records**, beyond the first24 previously audited. IDs and exact output hashes were frozen in memory and a local snapshot **before** examining sources/traces; later synced records are excluded. The final table binds this report to that snapshot. Raw source: `experiments/results/20261129_original60_json_stream/evaluations`. Controls are frozen historical repetition2/resident, using the same exact-ID/schema/model checks. No code, scoring rules, raw records, or prompts were changed.

## Snapshot results

31 schema-valid completions, one expected compiler rejection (M287), one generation deadline (B-kb_1028). Semantic results: **5 pass, 25 fail, 1 needs review, 2 unavailable**. These are the additional33, not full-suite totals.

Against old ours: **2 repaired, 6 regressed, 15 persistent failures, 2 stable passes, 8 not comparable**. Repairs M052/M267; regressions S03, B-kb_831, M276, M269, T15, T19. M253 newly completes and passes after old rejection; it is not classified as repaired factual output because no old answer existed.

Successful historical plain/XGrammar controls are useful on many tasks, but both controls also fail several Kubernetes, collection, and extraction tasks below. Source text remains the oracle. Do not count those tasks as a demonstrated baseline advantage.

## Highest-priority evidence beyond whitespace and scalar-prefix effects

| Case | Source-supported answer vs actual output | Direct trace evidence | Interpretation / next diagnostic |
|---|---|---|---|
| **M284** | Source tanker/corroded and corresponding report/certificate. Ours cargo/good, omitting associated fields. Plain/XG pass. | Step1 after `"vessel_type":"` blocks argmax `tank`, emits `cargo`, removed mass rounds to1. Step4 blocks `cor`, emits `good`, mass0.965. Neither rejected token begins with whitespace. | **Branch-specific property order restricts the chosen prefix.** Follow-up inspection of the corrected-scope prepared artifact found tanker slots `[hazmat_certificate_id,vessel_type]`, other slots `[vessel_type,hazmat_certificate_id]`; corroded requires report before controller, other branches start with controller. Selecting the controller key first therefore eliminates the desired branch. This is not evidence of a globally absent branch or token-mask implementation dropping it. CPU replay is assigned separately. |
| **M276** | Source: “milk was unpasteurized — the wheels are raw”. Ours pasteurized; plain/XG raw. | Step3 samples property-key prefix `paste`; deterministic span after sample4 inserts `urization_status":"pasteurized","`. Model never samples the value `pasteurized` separately. | **A field-name decision determines a semantic value.** Inspect whether colliding branch prefixes are merged/committed too early. This is stronger evidence than a prompt hypothesis, but the trace alone does not establish which implementation pass is responsible. |
| **S03** | Required extraction facts decompression_stop=true, stop_duration_min=18. Ours fabricates key `decompression_stop true,` with18. Both controls pass. | Step23 at key prefix `decompression_stop` rejects argmax `":` with removed mass near1 and samples ` true`. Step24 also blocks the preferred closing sequence. | **Known optional-key closure is suppressed.** Inspect fixed-key versus additional-key dispatch/serialization policy. A valid JSON result is not a faithful extraction. |
| **M262** | Source supplies three mitigation actions (dry-weather work, waterbars/recontouring, subsoiling). Ours empty list and ungrounded soil index0. Both controls pass. | At step16 after `[`, model samples `],"`, also unblocked argmax; mass0.001. | **Premature semantic list completion**, not directly evidenced as masking pressure. An extraction-completeness prompt is an appropriate controlled test. |
| **M269** | Source explicitly lists invoice, service receipt, estate paperwork, and original box. Ours empty provenance list, missing box. Both controls pass. | Step12 closes array with unblocked argmax `],"` (removed mass0.439 elsewhere); final step19 rejects whitespace-bearing ` ,"` (mass0.993). | Two mechanisms: learned empty-list choice and whitespace-affected optional-field continuation. Do not attribute the empty list to the later whitespace rejection. |
| **M304** | Source names **two distinct sensors**, one with -0.02 offset, one with no recorded offset. Ours repeats SEN-9C3D **four times**, each with invented0. Both controls also fail. | Steps38/55/72 sample unblocked argmax `},{"` with near-zero mass removed. | **Repetition/collection identity**, not merely early stopping. Mask2 guarantees schema shape, not source-distinct entities where `uniqueItems` is absent. Prompt should request exactly source-listed entities without adding a new schema uniqueness rule. |

Step numbers are zero-based `calls[0].mask_metrics.per_step`. Tokens decoded using cached Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`. “Near1” means the logged numerical mass rounds to1, not a claim that the allowed distribution was mathematically empty.

## Other failure classes

| Class | Cases / exact discrepancy | Controls and evidence limits |
|---|---|---|
| **Missing optional facts** | M272 dial_patina_score38, complications list; M286 end_ph3.1; M274 materials list; M283 thread_denier1.2; T15 type=vertebrate; T17 both explicitly supplied notes (text and null); T19 germination87.5 | Plain/XG pass M286/M274/T19, both fail M272/M283/T15/T17. Omissions established from source; no causal mask claim without a decisive trace. Explicit source null in T17 is a requested value, unlike inventing null for a supplied nonnull value. |
| **Incorrect identifiers / missing extra facts** | M219 replaces FOS-A1B2C with FOS-1B2C3, keeps only1/3 dating methods, omits organic3.7; M324 KB-1B2C3 instead of KB-A1B2C and missing porosity0.72; T10 TANK-123 instead of TANK-A1B; T11 boundary_ref042581 instead of CPE-042581 | Both controls pass M219/T10/T11; plain passes M324, XG unavailable. These may overlap partial-scalar effects, but remain source failures until an independent corrected execution establishes repair. |
| **Nulls replacing supplied values** | B-kb_831 name=null instead of cpu; T14 pH=null instead of string7.2 and required=null instead of weekly, plus missing sedimentation0.012 | Plain passes B-kb_831, XG unavailable; both pass T14. Check corrected whitespace/scalar cohort before diagnosing an additional cause. |
| **Minimal Kubernetes documents** | B-kb_899 `{"items":[],"kind":"RuntimeClassList"}` for2 entries; B-kb_97/B-kb_95/B-kb_859 empty lists for1/1/2 entries; B-kb_159 `{"spec":{}}` instead of source-specified driver metadata/spec | Both controls fail most of these; XG unavailable on B-kb_899. Direct whitespace pressure: B-kb_899 step0 blocks ` [{"` and samples `[]`; B-kb_159 step0 blocks ` "` and samples `}}`, mass near1. These belong in the existing whitespace correction diagnostic, not evidence that extraction-completeness prompting alone will fix them. |
| **Schema-text contamination / wrong keys** | B-kb_451 nests data under empty/newline keys, then emits `$ref`/`type` schema text instead of ingress routes | Both controls fail. Step0 blocks whitespace; later steps suppress expected object/key continuations and sampled output eventually resembles schema text. Source only describes example.com routes. Contamination is observed; its cause is not isolated. |
| **Deadline without complete document** | B-kb_1028 | Not a factual failure. Retain generation_deadline and inspect partial output independently; no semantic inference from an absent final document. |

## Pending source review: T03

Source explicitly states: **“no role designation was provided for this user.”** The third record is `{"score":84.3,"userId":"user_003","role":"undefined"}`. All IDs, scores, and the first two roles match. The schema makes `role` an optional string and supplies no sentinel convention.

This is **not** an invented concrete role such as admin. It could be a textual marker for missing information, but the task does not authorize that encoding and the reference omits the key. Keep **needs_review**, rather than silently declaring pass or factual failure. A consistent rubric decision is needed on unspecified string sentinels. The historical unconstrained output omits the third role and passes; historical ours/XG fail. No new manual-review entry is added by this audit.

## Recommended order of investigation

1. Investigate **M284/M276/S03** frontier decisions first: direct traces show source-relevant choices being unavailable or fixed implicitly. M284 already has a concrete branch-order explanation; test uniform controller-first serialization before assuming a missing alternative. Prompt changes cannot reliably recover an alternative that has already been removed.
2. Use the already separate mask-correction cohort to assess whitespace/partial-scalar cases. Do not merge original and corrected results.
3. Test the new explicit completeness prompt on **M262/M269** and missing-field cases with unchanged schemas. Check both recovered facts and unsupported additions.
4. Include **M304** as a repetition control: more output is not automatically more accurate. Report collection identity/count agreement, not just completion.

## Frozen additional IDs and output identities

| Task | Semantic state | Output SHA-256 |
|---|---|---|
| S03 | fail | `e8bb37b3212221fac11343e408a5c740d52c9dc2f1dd6a12c2436b3d8fd3a90d` |
| B-kb_899_Normalized | fail | `037327f3cfcbcc693da65dc78e2bf77f3cfb6051e7569bb27666ed58415374a3` |
| B-kb_451_Normalized | fail | `620b1ccd9e184af90e2e3d83dfac1c10de03ce98b926215dde781d5d7b10faee` |
| B-kb_831_Normalized | fail | `d6365a8c4cd1c0841433a36f8ea67ef537e2fe8d3c02785c83e39847f182b98e` |
| M-eval-042 | pass | `088d1d330579750b34105fe7bbfe808f3e466526b23181a9b08faebfdeb6466e` |
| M-eval-052 | pass | `bb11c202e612d0cd5d4490a30a3a7e94129c9a9bcaab5fc3f5b0959b43ca2394` |
| M-eval-253 | pass | `feab038c1198950f9e6e7c8a570f472e253df0277bfe400b6503362f7f9d75b7` |
| M-eval-219 | fail | `8933058396008342bf4a0a7fd458a60da51bff197a2f8fc1c678f53c87396186` |
| M-eval-262 | fail | `8e5ac9b930ffcc82c392c51b028139eb97dd6a3501405c0aeb051375e7aef952` |
| M-eval-267 | pass | `1ee7022950f5cd34f5bb0bcabb0243073148501d2558d92d532424aedba177e1` |
| M-eval-272 | fail | `9032b7fac66ca4420ef13db210891240a3c7b0b6519f7bf854109d28062ca0d4` |
| M-eval-276 | fail | `9a3d0acf686d287313c251c484f12ac645e332579dcc13d9949987dce21cf629` |
| M-eval-284 | fail | `732a4d071fd704f83448fc53b7b274fddd8dfc91f853ba2072a642411a163f35` |
| M-eval-286 | fail | `8d1f5f6a7230591bf9f792a3619cb9b0bfe3ce588a660a4af0fe199863f25a44` |
| M-eval-296 | pass | `51366432602cf5e336a120782005a32d495627f309f14594441b7c79e05a07b0` |
| M-eval-304 | fail | `cb9c39ed8bec4a5581752a4269e3a8d2b04f7b8d1e0e1ba2607a8e20d1b3d03c` |
| M-eval-269 | fail | `2bef623b7d5cf7145466e2e80dea990a5f7bc117912840c381452d4853647cab` |
| M-eval-274 | fail | `4b2957290c981e7a92f0a97ccdf5795bd9c526a5aa5ace0fc12cc21d09cfbaf1` |
| M-eval-283 | fail | `ca2d36013b8a65ba792c8a898ada9809b44533d32bf37eb5cc7d78ebd93bc7c0` |
| M-eval-287 | unavailable | `no output` |
| M-eval-324 | fail | `1aa7223a749743d00f5d2017dc6b7eee67277f8a81a28a21a0b20fe229d80803` |
| T10 | fail | `15b9ec56f30af2b2cc72470f33bf6825ae85e4fc4ca7cea9577fdd582e1beb43` |
| T11 | fail | `73dbe65c98e41b66e2f4022bf70a2323ed5316d933b499d861f3984e9ed5ffb2` |
| T03 | needs_review | `46277350a8eba7fb31d383aaca0bc042ac67a3ee6d5809912fa069b221d83fc6` |
| T14 | fail | `af67fd2734a2a8e9a3dec55ab35f4b3dc200205132745debf66449d80732b3bf` |
| T15 | fail | `dc90eb1f70f11a0b6dcabd14c197bcf8aa7b7e624b1e6266623ad6aa13618519` |
| T17 | fail | `84c0ca274bfe8289219f448a7b276b2911596b7f7d7ac06e0a128ec856d30d78` |
| T19 | fail | `6a3f9043fee8396b16c44bd29babb28dad781de0e314d19ae24a4e30247f6a26` |
| B-kb_97_Normalized | fail | `8146c522be5db83939af7099644be2420593b6de289a6149b2ccb172df934353` |
| B-kb_95_Normalized | fail | `8146c522be5db83939af7099644be2420593b6de289a6149b2ccb172df934353` |
| B-kb_859_Normalized | fail | `4dff84c669ed56c8a81156263e5255874f9d6a8b65efdf1e297797ea5d289f5a` |
| B-kb_159_Normalized | fail | `0a8c66915e7650a983e48ce72a44486d1f3902d3c2b7d136c12835e872072f3f` |
| B-kb_1028_Normalized | unavailable | `no output` |
