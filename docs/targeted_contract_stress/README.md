# Separating contract tests — November 25, 2026

This is a **targeted development set**, selected to expose specific enforcement and completion differences. It does not replace the frozen [24 original tasks](../benchmark_contract_tasks/README.md), estimate general benchmark coverage, or establish a learned-model win.

## What is frozen here

[Tasks, schemas, prompts, references and probes](tasks.json): **14 cases, 76 probes**. S01–S05 preserve five complete original mdonigian schemas and prompts. S06–S14 are explicitly authored mechanism tests and controls, not original benchmark tasks. References are used only after generation. The original conditional references are witnesses, not necessarily fully grounded answers to their source prompts.

S13 was added after the first replay warned that XGrammar ignores length alongside `pattern`. S14 was added to exercise bounded completion. This selection history is recorded in the manifest. The 12-case initial replay remains in `mask_replay_v13.json`; the expanded 14-case replay is `mask_replay_v13c.json`. Their manifest hashes differ intentionally.

## Measured enforcement differences

[CPU token-mask replay](mask_replay_v13c.json), XGrammar **0.2.8**, llguidance **1.9.1**, pinned Qwen tokenizer. There is **no model inference** in this table. Baseline candidates are replayed through actual token masks including EOS. Our candidates are steered through the real compiler/generator, preserving the candidate or reporting rejection; they are not repaired. Independent JSON Schema validation supplies probe labels.

| System | Schemas compiled | Invalid probes admitted | Valid probes blocked |
|---|---:|---:|---:|
| Our compiler/generator | 14/14 | **0/37** | **0/39** |
| XGrammar, fixed key order | 14/14 | **23/37** | 0/39 |
| XGrammar, arbitrary key order | 14/14 | **25/37** | 0/39 |
| llguidance, strict translation | 4/14 | 0/10 on compiled cases | 0/7 on compiled cases |

llguidance's other ten schemas fail compilation. That is different from admitting invalid output. Its denominators exclude those schemas; they are not hidden generation successes.

| Cases | Feature | Concrete invalid instance admitted by fixed-order XGrammar | Our behavior | llguidance strict |
|---|---|---|---|---|
| S01, original eval-255 | Optional guard: absence still satisfies `properties` condition | `{"cave_aisle":"North Passage 3","affinage_weeks":16}` lacks required lineage | Requires lineage on the absent-controller branch | Rejects conditional keywords |
| S02, original eval-257 | Required controller, then/else requirements | `{"freshwater_influence":false,"sedimentation_rate":0.8}` lacks salinity | Requires the selected branch's field | Rejects conditional keywords |
| S03, original eval-258 | Guard explicitly requires controller presence | `{"callsign_prefix":"CAVE-A","max_penetration_m":320.5,"decompression_stop":true}` lacks duration | Requires duration when true; allows absence otherwise | Rejects conditional keywords |
| S04, original eval-319 | Absent controller takes else when guard requires presence | Record without controller or `edibility_notes` | Requires notes in that branch | Rejects conditional keywords |
| S05, original eval-323 | Required false controller activates else | `{"spores_observed":false}` lacks odor | Requires odor | Rejects conditional keywords |
| S06 | Finite uniqueness | `["red","red"]` | Removes selected values from future options | Rejects `uniqueItems` |
| S07 | Unique array, exactly one red/green item | `["red","green"]` | Preserves exactly one matching item | Rejects unsupported collection constraints |
| S08 | Nonunique array, exactly two ready items | `["ready","ready","ready"]` | Allows repetition but enforces matching count | Rejects unsupported collection constraints |
| S10 | Presence dependencies and a cycle | `{"request":"approved"}` lacks review and audit | Propagates transitive requirements | Rejects `dependentRequired` |
| S12 | Finite exclusion | `"secret"` despite `not: {const: "secret"}` | Removes the forbidden semantic option | Rejects `not` |
| S13 | Pattern **and** independent length | `"AB"` matches `^[A-Z0-9]+$` but violates length eight | Intersects DFA with string-length constraints | Supported |

S09 is a regex control whose pattern already imposes the specified length. S11 is the deterministic-envelope budget experiment. S14 is an unbounded array; valid/invalid probes alone do not exercise completion. Keep these controls in the report even when all systems pass.

## Controlled completion result

[Adversarial token-preference experiment](adversarial_completion.json), using actual Qwen tokenizer IDs and actual baseline/native masks:

```json
{"type":"array","items":{"const":"a"},"minItems":1}
```

Every system has an **eight-generated-token cap**. Our generator also has a **32-byte output limit**. The deterministic token preference favors another item over closing the array; no learned model or source semantics is involved.

- Our bounded count hole returns `7` plus EOS in **two tokens**. The generator emits seven `"a"` values, completing valid JSON in 29 bytes.
- XGrammar, arbitrary-order XGrammar, and llguidance consume **eight tokens** and leave `["a","a"` unfinished under that policy.

This demonstrates a specific completion-policy advantage. It is **not a claim that the baselines cannot complete this schema**, proof of nontermination, or evidence that seven items answers S14's request for three. The controlled policy deliberately tests conformance/completion, not semantic correctness. Learned-model runs and token-budget curves remain separate measurements.

## Live comparison protocol

The driver now includes true **plain whole-document decoding**, independently of our unmasked-hole condition. Compare the same model, source information, reasoning mode and total generated-token cap. Count compile errors, malformed JSON, invalid instances, incomplete-at-budget outputs, valid-but-wrong answers, and correct answers separately.

```sh
python -m implementation.live_comparison \
  --manifest docs/targeted_contract_stress/tasks.json \
  --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --vocabulary implementation/build-linux/vocabulary-8b.json \
  --systems ours_local_masks plain xgrammar xgrammar_any_order llguidance \
  --max-tokens 2048 --output REPORT.json
```

Run a separate small-budget curve for S11, where deterministic metadata dominates output, and S14. Do not compare reasoning-on ours to reasoning-off baselines as the main result. Preserve failed runs. No live outcome is asserted here until raw GPU results are synced and analyzed.

## Compiler progress and remaining work

New constructors: anchored ASCII-positive regular languages and native DFA hole masks; finite matching arrays with repetition; closed-object positive `dependentRequired` closure (chains and cycles). They preserve alternatives within the declared output budget. General regex syntax, open-object dependencies and interacting constructors still have explicit gaps.

The original 24-task suite still has **five implemented generation schemas**, **five expected rejections**, and **fourteen pending generation targets**. Regex lowering now exposes numeric assertions as the next blocker on thirteen targets; the remaining target first rejects its dialect. Finishing those constructors is still necessary. Neither these targeted successes nor unit-test counts establish that the compiler is finished.

### Semantic scoring of selected tasks

Local development rubrics in `implementation/semantic_scoring.py` score S01 and S03 against explicitly supplied facts, and S06–S14 against their explicit extraction/list/selection requests. S04 checks the four concrete source facts; optional edibility-note paraphrases are not judged. S02 only requests a satisfying witness, so its arbitrary reference values are **not** semantic ground truth. S05 omits the required spore count in its source: an explicit `EVIDENCE_MISSING` at `/spore_count_estimate` is the grounding-policy target, separately from schema completion. These are transparent development rubrics, not official upstream benchmark scores.

## First learned-model smoke: Qwen3-8B, reasoning off, 128-token cap

Raw GPU artifacts were synced to the Mac before analysis. [Raw report](../../experiments/results/pilot_20261125_targeted/smoke-8b-128.json) · [Independent validation and semantic scores](../../experiments/analysis/pilot_20261125_targeted/smoke-8b-128.json).

| Selected task | Ours | Plain | XGrammar fixed / any-order | llguidance strict |
|---|---|---|---|---|
| S06: return green then blue, `uniqueItems: true` | Correct; 4 generated tokens | Correct; 7 tokens | Both correct; 7 tokens each | Compile rejection: `uniqueItems` |
| S11: 20 required constant metadata fields + requested air shipping | Correct 1,125-byte JSON; 2 generated tokens | Incomplete JSON at 128 tokens | Both incomplete JSON at 128 tokens | Incomplete JSON at 128 tokens |

All successful outputs passed independent schema validation and explicit task rubrics. All four S11 baseline partial outputs were unparseable JSON. These are two selected development tasks, not an overall coverage estimate. S06 is **not** an observed model-generation failure for XGrammar or plain decoding; the separate mask probes establish its unenforced uniqueness constraint.

S11 demonstrates deterministic structure emission under a model-generated-token cap. The baselines in this serial diagnostic driver do not fast-forward forced tokens. It does not establish superiority over optimized forced-token serving, general nontermination, or throughput. First-use XGrammar setup encountered a TVM optional-extension build warning and continued through its fallback; cold timing is not a speedup result. A 14-task comparison at 2,048 tokens was launched after this smoke was inspected; its results remain pending.

Reproduce the local derived report:

```sh
.venv-structured-gen/bin/python -m implementation.analyze_comparison \
  experiments/results/pilot_20261125_targeted/smoke-8b-128.json \
  --manifest docs/targeted_contract_stress/tasks.json \
  --output experiments/analysis/pilot_20261125_targeted/smoke-8b-128.json
```

## Completed 2,048-token GPU comparison

Qwen3-8B, pinned revision, reasoning off, seed 0, no retries; 70 unique task/system rows independently revalidated after syncing raw data to the Mac. This is a selected development suite, not representative coverage.

| System | Schema-valid documents / 14 | Semantic rubric passes / 13 scored tasks |
|---|---:|---:|
| Our local masks | 14 | 11 |
| Plain | 13 | 11 |
| XGrammar, fixed order | 13 | 12 |
| XGrammar, any order | 14 | 12 |
| llguidance, strict | 4 | 4 |

S02 is witness-only and has no semantic score. S05 expects explicit abstention under our grounding policy; all document-producing systems invented a missing measurement. Our S10 output was `{}`: valid under the schema, but wrong for the request to include three approved fields. Its presence prompt asks about source evidence but fails to emphasize explicitly requested values; this needs a generic prompt correction and a new measured run.

Fixed-order XGrammar exhausted 2,048 tokens on S02; its any-order configuration succeeded. Plain decoding violated S12's negation constraint. llguidance rejected ten schemas at compilation. All other successful documents passed validation. There were no observed schema violations from either XGrammar configuration among completed documents, despite separate mask-replay evidence of unenforced constraints.

The earlier S11 128-token completion advantage disappears at 2,048 tokens: every system completes. Neither run includes forced-token fast-forwarding in the baseline adapter, and cold setup costs prevent a serving-throughput claim.

[Raw report](../../experiments/results/pilot_20261125_targeted/full-8b-2048.json) · [Independent analysis](../../experiments/analysis/pilot_20261125_targeted/full-8b-2048.json).

### Presence prompt follow-up (v14)

A generic presence stem now asks whether the original request explicitly asks for a field or supplies its value, rather than asking only about source evidence. On an independent S05/S10 rerun, S10 correctly includes all three approved fields (8 generated tokens); S05 still invents a count (16 tokens). Both documents are schema-valid, but only S10 passes its semantic rubric. No retry, reference-answer injection, or schema change was used. This two-task rerun is not a new 14-task aggregate.

[Raw presence rerun](../../experiments/results/pilot_20261125_numeric/presence-8b-2048.json) · [Independent analysis](../../experiments/analysis/pilot_20261125_numeric/presence-8b-2048.json). S05 uses our custom grounding policy; baselines currently do not have the generator's typed abstention protocol, so a future abstention advantage must disclose that interface difference.

### Evidence-gate ablation: negative result

On the same S05/S10 cases, the separate evidence classification did not improve accuracy with reasoning off. S05's gate selected “supported” for the unspecified numeric count, and the generator again emitted 42. It used 22 tokens versus 16 without the gate. S10 remained correct at 8 tokens (its finite choices do not invoke this gate). The gate remains experimental and disabled by default; it is not a factual-correctness guarantee.

[Raw gate run](../../experiments/results/pilot_20261125_numeric/evidence-8b-2048.json) · [Independent analysis](../../experiments/analysis/pilot_20261125_numeric/evidence-8b-2048.json). All three v14 runs completed; raw files and the build/run log were synced to the Mac with no rsync differences before analysis.
