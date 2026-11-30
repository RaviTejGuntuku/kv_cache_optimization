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
| Complex object/collection | Existing decomposed decisions, with clearer semantic questions | Existing constructor execution |

`null`, `false`, `0`, `""`, and `[]` are values, not missing. The missing sentinel cannot collide with the supported scalar/array answer. Simple lists include scalar-item arrays, supported scalar uniqueness/matching constructors, and scalar tuples. Optional nullable-list unions and complex record lists may still decompose.

Finite indices remain stable across repeated item menus. A removed alternative leaves a gap; indices are never reassigned. The next user turn acknowledges the resolved value. Actual sampled assistant answers and their token IDs remain intact in history/KV.

The stable-index DFA is prepared and sealed with the artifact. Its capacity is derived from the number of plan sites and maximum menu width, bounding the union of their alternatives without enumerating execution paths. It is not a schema rejection threshold. Runtime excludes currently unavailable IDs.

The DFA has logarithmic state count in this capacity, but this implementation enumerates unavailable IDs at question setup and checks membership in the current menu. Setup therefore scales with capacity times menu size, not logarithmically. Optimize only after the semantic evaluation identifies whether it matters.

## Context and masks

The first request contains a system protocol and the original task/source/schema as request data. Upstream instructions to produce a full document remain visible, but the system protocol explicitly restricts each reply to the current question. Exact embedded schema spellings are not duplicated. Source instructions are not removed using ad hoc text rules.

Later turns append only the question and, where relevant, the preceding category acknowledgment. Original context and previous answers remain in the same conversation. Each new document starts with fresh model state.

Optional values and simple lists use a local constructor frontier, never a whole-document frontier. Native constructor templates are prepared before generator-ready; the active template is restricted to the suffix-reserved document allowance. Vocabulary registration is shared across local holes. Local token masks are computed from that frontier; they are not yet persisted token transition tables. Existing scalar masks remain reusable tokenizer-linked tables.

The answer budget is a byte-complete-vocabulary upper bound plus EOS. The runtime permits EOS only when the local answer is complete. It accepts the answer once and commits it atomically. No regeneration, silent answer repair, or retry follows a failed answer. Context/window/deadline exhaustion remains an operational failure.

## Concrete regression targets

| Original failure | Changed interface | CPU evidence |
|---|---|---|
| M052 omitted source-supported density before asking for its value | `/speleothem_density_per_km` is one value-or-missing answer | Full original schema, reference reachable, schema-valid |
| M262 predicted seven actions after seeing seven trails | `/mitigation_actions` is one complete-list answer | No count decision for this list; full reference reachable |
| M219 used shrinking/renumbered dating-method menus | `/dating_methods` is one complete-list answer | Full reference reachable; no per-item menu for this list |

Actual rendered chains: [CPU fixture walkthrough](../../experiments/analysis/notes/semantic_question_cpu_fixtures.md). Fixture answers are test inputs only, never part of a model prompt.

CPU preflight of all original60 schemas: **58 compiled/certified and reached semantic runtime ready; two expected policy rejections; zero discrepancies**. This checks startup, not every possible runtime path. The real Qwen3-8B vocabulary smoke on M262 also admitted every scripted target token, completed six question calls, and produced the schema-valid reference. These are explicitly non-model checks; no learned semantic improvement has been measured yet.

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
