# Deterministic semantic questions — implementation and evaluation contract

Branch: `codex/semantic-question-lowering`. Interface: `semantic_questions` / `semantic-questions-v1`.

This replaces neither historical results nor their interfaces. It is a new, one-shot interface to test on the **original 60-task workload**, with the same source prompts and schemas. CPU fixture success is not evidence of model semantic improvement.

## Deterministic lowering

The compiler emits its existing constructor plan. In the new native execution mode, constructor types determine question boundaries. The Python backend renders fixed stems and plan/source-schema metadata. No model writes questions, infers groups, or chooses a prompting strategy. The prompt backend never receives a reference answer.

| Constructor/decision | Model answer | Runtime work |
|---|---|---|
| Finite category or branch controller | One stable option index, paired with an explicit semantic value in the menu | Map index to the native alternative; enact schema consequences |
| Required scalar | Its JSON value | Check its local domain and serialize it |
| Optional scalar or simple list | Its JSON value, or `{"missing":true}` | Derive presence, propagate dependencies, and commit the value atomically |
| Required simple list | One complete JSON array | Derive count; enforce bounds, uniqueness, and supported matching constraints |
| Independent scalar dictionary | One complete JSON object for this field | Enforce key/value domains, property bounds and duplicate-key exclusion; commit the mapping atomically |
| Complex object/collection | Existing decomposed decisions, with clearer semantic questions | Existing constructor execution |

`null`, `false`, `0`, `""`, and `[]` are values, not missing. The missing sentinel cannot collide with the supported scalar/array answer. Simple lists include scalar-item arrays, supported scalar uniqueness/matching constructors, and scalar tuples. Optional nullable-list unions and complex record lists may still decompose.

Finite indices remain stable across repeated item menus. A removed alternative leaves a gap; indices are never reassigned. The next user turn acknowledges the resolved value. Actual sampled assistant answers and their token IDs remain intact in history/KV.

The stable-index DFA is prepared and sealed with the artifact. Its capacity is derived from the number of plan sites and maximum menu width, bounding the union of their alternatives without enumerating execution paths. It is not a schema rejection threshold. Runtime excludes currently unavailable IDs.

The DFA has logarithmic state count in this capacity, but this implementation enumerates unavailable IDs at question setup and checks membership in the current menu. Setup therefore scales with capacity times menu size, not logarithmically. Optimize only after the semantic evaluation identifies whether it matters.

Scalar-map grouping is enabled after the first completed GPU cohort. It covers open objects with no declared slots and scalar-valued additional properties, or compiled dictionaries whose value domains independently resolve to scalars. Static scalar references are resolved ahead of generation. Optional maps retain their presence decision, followed by one complete-map question: `{"missing":true}` is valid map data, not an omission sentinel. Fixed-field objects, nested values and complex record lists remain decomposed. This change preserves the original constructor constraints and does not broaden schema acceptance.

## Context and masks

The first request contains a system protocol and the original task/source/schema as request data. Upstream instructions to produce a full document remain visible, but the system protocol explicitly restricts each reply to the current question. Exact embedded schema spellings are not duplicated. Source instructions are not removed using ad hoc text rules.

Later turns append only the question and, where relevant, the preceding category acknowledgment. Original context and previous answers remain in the same conversation. Each new document starts with fresh model state.

Optional values, simple lists and scalar maps use a local constructor frontier, never a whole-document frontier. Native constructor templates are prepared before generator-ready; the active template is restricted to the suffix-reserved document allowance. Vocabulary registration is shared across local holes. Local token masks are computed from that frontier; they are not yet persisted token transition tables. Existing scalar masks remain reusable tokenizer-linked tables.

The answer budget is a byte-complete-vocabulary upper bound plus EOS. The runtime permits EOS only when the local answer is complete. It accepts the answer once and commits it atomically. No regeneration, silent answer repair, or retry follows a failed answer. Context/window/deadline exhaustion remains an operational failure.

## Concrete regression targets

| Original failure | Changed interface | CPU evidence |
|---|---|---|
| M052 omitted source-supported density before asking for its value | `/speleothem_density_per_km` is one value-or-missing answer | Full original schema, reference reachable, schema-valid |
| M262 predicted seven actions after seeing seven trails | `/mitigation_actions` is one complete-list answer | No count decision for this list; full reference reachable |
| M219 used shrinking/renumbered dating-method menus | `/dating_methods` is one complete-list answer | Full reference reachable; no per-item menu for this list |

Actual rendered chains: [CPU fixture walkthrough](../../experiments/analysis/notes/semantic_question_cpu_fixtures.md). Fixture answers are test inputs only, never part of a model prompt.

CPU preflight of all original60 schemas: **58 compiled/certified and reached semantic runtime ready; two expected policy rejections; zero discrepancies**. This checks startup, not every possible runtime path. The real Qwen3-8B vocabulary smoke on M262 also admitted every scripted target token, completed six question calls, and produced the schema-valid reference. These are explicitly non-model checks. The subsequent completed GPU cohort is reported separately below.

## Measured evaluation

Run ours only on all original 60 tasks: Qwen3-8B, reasoning off, mask2, one generation per task, no retries, source and task identities preserved. Compare schema conformance and source-grounded semantic correctness against saved historical outputs. Historical timing is not a paired performance comparison.

Record compilation/preparation, generator initialization, generation and independent validation separately; CPU/GPU memory; generated tokens; full prompt chains; raw output; per-token removed probability mass and blocked argmax diagnostics. Keep a separate output directory and frozen source/runtime hashes. Report improvements and regressions, not just a net score. M-eval-287 and T20 remain deliberate policy rejections.

The initial GPU pilot exposed a legacy diagnostic bug: its auxiliary integer-syntax mask excludes legal integer-valued decimal spellings such as `3.0`, causing a false `FULL_MASK_NOT_SUBSET_OF_SYNTAX_MASK` error. The corrected interface records probability mass removed by the actual full local mask only, without this auxiliary comparison. The enforced full mask is unchanged. Preserve the stopped pilot separately; run the corrected version in a fresh results directory, with no within-document retries or repairs.

```sh
.venv-structured-gen/bin/python -m implementation.optimization_pilot \
  --interface semantic_questions \
  --output experiments/results/NEW_ORIGINAL60_SEMANTIC_QUESTIONS \
  --generation-seconds 300
```

GPU execution requires a new authorized session. Do not launch the superseded whole-document-stream cohorts.

## Explicit limitations of this first implementation

- Automatic related-field grouping is not enabled. The renderer supports only explicitly compiler-supplied groups; no heuristic grouping is claimed.
- Complex collections still have decomposed count/presence decisions. This experiment tests the targeted scalar/simple-list changes, not a complete solution to every granularity problem.
- Literal category names are supported by the pure renderer, but the integrated evaluation path currently uses stable indices. No measured advantage of either encoding is claimed.
- Required-value missing-evidence failure frames are not yet available through every strict local mask. Do not claim the model can always report unsupported facts instead of choosing a legal value.
- Schema-valid output is independently checked; semantic correctness still belongs to the model and must be evaluated. There is no formal verification claim.

## Schema invariant and stopping semantic tuning

User clarification, 2026-11-29: schema conformance is the first-class priority. Never weaken constraints, accept malformed values, drop required facts, or silently repair outputs to improve semantic scores. Successful documents must satisfy the original supported schema; rejected schemas and execution failures are separate outcomes. Independent validation and regressions support this engineering contract; they are not a formal proof of the implementation.

Investigate demonstrated interface defects first. Attribute remaining semantic errors cautiously: verify that source context reaches the model, the correct answer is reachable under masks and limits, and option mapping/history are correct. A baseline success shows the model can answer under another interface, not that our current interface has exhausted its possibilities. Conversely, shared failures do not prove an intelligence limit: scoring/source ambiguity and common prompt defects remain possible. After evidence-driven prompt alternatives stop improving aggregate results without regressions, record residual failures and stop tuning rather than promise perfect semantic accuracy.

Inter-model variation is an explicit hypothesis. A smaller model such as Mistral-7B may benefit more from deterministic structural generation, but this requires matched per-model evaluation; parameter count alone does not establish the effect. Keep reasoning settings, source tasks, no-retry policy and schema validation consistent, and report schema conformance separately from factual correctness. No additional GPU session is authorized by this design note.
