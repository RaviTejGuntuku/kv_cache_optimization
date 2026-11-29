# Hole prompts and answer-budget ablation

**Goal:** remove internal representation duplication from hole prompts, then separately measure whether larger answer budgets improve completion. This is a new immutable experiment cohort—not a replacement, retry, or relabeling of the primary replay. No primary GPU configuration changes are implied.

## Measured context failures

Measured directly from the saved failing call's `input_text` and `input_ids`. Character counts are Unicode characters, **not tokens**; token counts use the recorded model tokenizer. The recorded stop reason is an input-context failure, before further generation.

| Task / model | Attempt / failing call | Input characters / tokens | Dominant cause |
|---|---|---|---|
| stress42 / Mistral Small 24B | `8c84a97416bb665d006da1a3`, call 4 | 127,485 / 34,016; context 32,768 | Four options containing escaped internal `schema_json`: **96,968 characters (76%)**. Original request 16,978; local schema 9,930; prior reasoning 2,088. Committed state is only 75 characters. |
| stress42 / Mistral 7B | `665c755ee80748ab4c6d76da`, call 4 | 129,504 / 39,325; context 32,768 | Same four options, 96,968 characters. Prior reasoning is larger: 4,819 characters. This is not an accumulated-history failure. |
| stress43 / Qwen3 8B | `7911652d821fb8ef573993a2`, call 144 | 661,071 / 192,948; context 40,960 | **Already decided: 633,951 characters (96%)**, with 10,331 committed entries. `/organizational/funder` accounts for 10,235 entries and 602,959 characters of separately serialized entries. |

Evidence: [saved attempts](../experiments/results/20261127_headroom44_replay/attempts). Exact filenames are the attempt IDs above with `.json`. Source renderer: [headroom_replay_ours.py](../implementation/headroom_replay_ours.py), `hole_prompt`; state packet construction: [run_semantic_tasks.py](../implementation/run_semantic_tasks.py), `prompt_packet`.

In stress43, **10,327 committed entries have an already serialized ancestor**. The completed funder array appears as a whole array, as thousands of descendant entries, and inside the completed organizational object. One completed organizational value already contains the information. A read-only reconstruction retaining only highest completed ancestors and decoding `serialized_json` once reduces this committed section from **633,951 to 32,558 characters, four entries**. That is lossless deduplication, not selective context truncation. These are character savings; token savings and actual context fit require measuring the new rendered prompt with each model's tokenizer.

The large completed funder array is also a model decision with many deterministic empty objects. Removing duplicate paths does not justify changing that choice, capping array length, or pretending this is a tiny document.

## Concrete prompt changes

Use deterministic stems and retain original task/source, prior reasoning, decision pointer, option indices, and applicable domain restrictions. No new “choose the smallest count” instruction, source truncation, or semantic-summary model call.

| Before | Proposed after | What must remain invariant |
|---|---|---|
| `0: {"schema_json":"{\"allOf\":[...full repeated object...]...}"}` and three similarly huge options at `/items/0` | Shallow summaries of each actual branch, retaining its option index and unconditional field constraints. Do not infer a MOVIE/TVSHOW/etc. label unless the emitted option actually proves that discriminator | Exact runtime index mapping; every feasible option; original schema remains in original request. Extract labels from enforced branch constraints, not guessed prose. Preserve distinguishing requirements, not merely short names. |
| `"/organizational":{"serialized_json":"...whole object..."}`, plus `"/organizational/funder":...`, plus thousands of indexed descendants | One decoded completed value at `/organizational`; similarly retain other highest completed ancestors | Remove a descendant only when a completed ancestor contains the same value. Incomplete ancestors or contradictory metadata require explicit handling, not silent dropping. |
| Internal `@schema` plan metadata and nested serialized JSON mixed into “Already decided” | User-level committed JSON values; current enforced local constraints and meaningful branch information appear in their own sections | Dropping internal wrappers must not drop constraints or a selected alternative relevant to the hole. Runtime artifact remains unchanged. |
| Generic choice question beside internal plan objects | `Decision: /items/0/type` (or actual decision pointer); `Question: Choose the option that best satisfies the original request. Answer: one option index.` | Do not invent a different pointer or claim the native decision is literally a scalar field if it selects a whole branch. A display label may explain the branch. |

For stress43's failing decision, the two options already are short: `0: "FILAMENT"`, `1: "PARTICLE"`. Simplifying options alone cannot fix this failure; committed-state deduplication is essential.

Keep the first concise experiment **lossless with respect to task/source and completed values**. Restricting context to same-record fields is a separate experiment: JSON Schema dependencies describe validity, not all semantic dependencies between facts in the user's request. It must not be advertised as a semantics-preserving optimization.

## Frozen comparison contract

Create a new manifest/cohort with immutable hashes before model execution. Suggested factorial design:

| Factor | Values / invariant |
|---|---|
| Our prompt renderer | Existing full renderer; new concise renderer |
| Aggregate answer-token allowance | **4,096; 8,192; 16,384** |
| Reasoning | Same protocol and 4,096-token budget in every cell; no new reasoning between holes |
| Other model settings | Same model revision, tokenizer/chat template, seed, sampling parameters and context limit as the primary replay |
| Other system limits | Same 32,768 document-byte limit, numeric profile, 128 recursive-call profile, and 600-second request deadline; no hole-count cap |
| Baselines | Unconstrained, XGrammar fixed order, XGrammar any order, llguidance at each answer allowance, if included in the new cohort; renderer factor applies only to ours |
| Attempts | Exactly one attempt per task × model × method × prompt × budget cell. No recovery retry, repair, fallback witness or alternate seed inside a cell |
| Scope | Include the named stress42/stress43 failures, at least one previously successful control, and preregister all selected tasks/models. Do not select only successes after running |

The baseline needs no duplicate run for our renderer factor. Preserve its single outcome at each model/task/budget cell and join it to both renderer comparisons. Use one compiler/runtime revision throughout this new cohort; do not mix a new compiler's concise result with an old compiler's full result as a prompt-only causal comparison.

If reasoning is not reused exactly between cells, record its hash and disclose variation. Prefer the same fixed seed/protocol or an explicitly frozen reasoning artifact for the within-cohort prompt comparison. Reusing a prior output as new task evidence is not allowed. Parallel hardware can vary as previously authorized, but timing comparisons must name hardware and not imply identical throughput conditions.

**Budget accounting:** ours charges every sampled hole-answer token, including per-hole EOS, against the aggregate answer allowance; deterministic JSON bytes are separate. Baselines charge all sampled document-answer tokens, including EOS. These are equal model-token allowances, not equal document sizes. Report both sampled tokens and final serialized-document tokens/bytes.

Record completion/validity, compiler rejection, unsatisfiable/limit rejection, model/runtime exception, validator error, answer-budget exhaustion, reasoning-budget exhaustion, deadline and context exhaustion separately. Include per-call input tokens, peak input tokens, cumulative prefill tokens, hole count, sampled answer/EOS tokens, compile time, model time and total latency. A longer answer budget can still hit the unchanged deadline; report this as a deadline-censored observation, not proof that the token budget was insufficient.

## What token reservation can and cannot guarantee

The current adapter passes **all remaining answer tokens** to each hole mask. Local mask completion can reserve enough tokens to finish that hole; it does not reserve enough for every future hole. Finishing the current string can therefore leave zero tokens for an obligatory later enum choice. Compiler byte feasibility is not a model-token completion certificate.

Example: a required string followed by a required two-option decision. If the string uses all remaining tokens including its EOS, the later option cannot be answered. Increasing the budget makes this less likely but does not prove completion. Conversely, deterministic punctuation and fixed fields consume no sampled answer tokens in our runtime, so counting final-document tokens as remaining model work would be wrong.

| Approach | Narrowly implementable claim | Limitation |
|---|---|---|
| Track aggregate remaining tokens and current-hole completion distance | Existing accounting plus transparent per-hole diagnostics; fail explicitly when no tokens remain | No global completion guarantee |
| Reserve a certified minimum for a known fixed suffix of finite choices | For each forced future response, compute tokenizer/mask minimum including EOS, sum only where continuation really is fixed, and subtract from current allowance | A numerical minimum is necessary but insufficient if later masks still allow expensive answers; each later hole must preserve its suffix reserve too |
| Refuse an array count that cannot fit even a proven token lower bound | Sound **infeasibility** pruning for that configured token budget when the bound is certified | Passing this test does not prove feasibility. Data-dependent holes, nested choices, and varying response encodings may cost more |
| General remaining-plan token certificate | Would certify a feasible continuation after each choice and token, respecting tokenizer, output state, uniqueness/matching and remaining limits | New cross-layer engineering; not supplied by existing byte tables. Do not claim this is implemented by setting a per-hole cap |

For an initial reservation experiment, restrict the proof to a fixed residual sequence of finite-choice holes with known masks/encodings and explicit EOS costs. Treat all other continuations as **uncertified**, rather than guessing a reserve or imposing an arbitrary hole cap. A loose upper-bound reserve can unnecessarily discard feasible semantic alternatives; a cheap single fallback witness does not meet the policy's alternative-preservation contract.

Prompt deduplication is the immediate low-risk fix. Measure the answer-budget ablation first; keep global token certificates as a separately named implementation/evaluation dimension so improvements are attributable.

## Authorized concise-context implementation rerun

The user explicitly authorized new attempts for the seven saved context-limit failures on November 27. Selection is frozen in `experiments/results/20261127_concise_context_rerun/selection-manifest.json`; each entry links the original attempt and its SHA-256. New attempt IDs and a separate ledger preserve both implementations.

- Qwen3-8B: stress43.
- Mistral-7B: stress20, stress27, stress42, stress45, control16.
- Mistral-24B: stress42.

The OCaml compiler emits a versioned prompt contract alongside its native artifact. The adapter renders those reusable stems using concise schema summaries, unchanged option indices, and losslessly deduplicated committed values. Original task/source text is retained for semantic tasks; only the recognized witness-only embedded schema is projected into local constraints because the engine still enforces the full schema. Shared reasoning remains present. No arbitrary truncation is applied.

This is a substantive implementation comparison, not a pure causal prompt ablation: two original failures also precede the current compiler fixes. Each new configuration gets one attempt, with no repair or retry. Model revisions, sampling/seeds, context limits, 4096 reasoning tokens, 4096 aggregate answer tokens, 600-second request limit and native runtime/mask binaries stay fixed. The compiler binary changes to emit the prompt contract; its source hash and binary hash are recorded.

Run isolated from the ongoing primary replay in `/root/kv_cache_research_concise`, writing `/workspace/concise-context-rerun`. Reuse only idle GPUs in the existing approved session, with its original safety deadline and lifecycle guard. Synthetic smoke precedes measured attempts. New prompt inspection and paired results live in their own website cohort; they never replace primary results.

### Observed concise-context results

All seven new attempts finalized. Three returned independently schema-valid documents: Mistral-7B stress42 (255.4s), Mistral-24B stress42 (185.7s), and Mistral-7B control16 (23.2s). The other four exhausted the unchanged aggregate answer-token budget. No new attempt hit its context limit or a runtime exception. This removes the observed context-overflow failure in this selected cohort; it does **not** establish bounded successful completion. Different generation paths also mean whole-run peak token counts are not matched-hole causal measurements.

The paired website retains original and new exact prompts. Machine-readable results and raw-artifact hashes are in [the separate summary](../experiments/results/20261127_concise_context_rerun/summary.json). Original replay finished all 511 eligible remaining cases: 876 finalized records overall plus four preserved earlier interruptions. The cohorts remain separate.
