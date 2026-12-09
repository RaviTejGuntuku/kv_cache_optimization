# SchemaMason experimental configuration

**Approved RunPod launch plan. No pod has been provisioned.**

## Research question

On the same model and structured-generation task, how do SchemaMason, XGrammar with jump-forward, strict LLGuidance, and vanilla decoding compare on validity, latency, token use, and mask pressure? The unit of comparison is a task–model pair. Each pair gets one attempt in each arm.

| Dimension | Setting |
|---|---|
| Tasks | Revised 60-task suite, with 53 retained tasks and seven replacements |
| Arms | SchemaMason with fieldwise generation and full local masks, XGrammar with arbitrary key order and jump-forward enabled, strict LLGuidance with forced spans enabled, and vanilla unconstrained decoding |
| Model precision | BF16 weights and compute, without quantization |
| Decoding | Strict deterministic mode, greedy decoding with `do_sample=False`, seed 0, reasoning disabled, one attempt per cell |
| Scale | **960 scheduled cells** = 60 tasks × 4 models × 4 arms. Each model has 240 cells. |
| Hardware request | One Secure Cloud RunPod pod with **four L40S GPUs**. Run one model per GPU in parallel. Approved maximum is **three hours** at **$1.30 per GPU-hour**, or **$15.60 in compute plus storage**. Confirm current availability and actual price before creating the pod. |
| Presentation scope | Use the new run for the matched four-arm comparison. Label historical results with their original cohort, configuration, and denominator. |

## Task suite

Use the same revised 60 tasks in all sixteen model–method combinations. Retain the original source prompt, schema, and upstream reference for each selected task. Use references only for evaluation. The [suite review](http://127.0.0.1:8771/best-prompt-review?view=suite#replacements) shows the expected answers and source records.

| Outgoing task | Replacement |
|---|---|
| `T15` | `mdonigian-eval-058` |
| `T20` | `mdonigian-eval-402` |
| `M-eval-219` | `mdonigian-eval-342` |
| `M-eval-262` | `mdonigian-eval-285` |
| `M-eval-076` | `mdonigian-eval-063` |
| `B-kb_159_Normalized` | `benchson_train-o39137` |
| `B-o60293` | `benchson_train-sp_375_Normalized` |

## Models and software

| Checkpoint | Pinned revision |
|---|---|
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` |
| `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| `mistralai/Mistral-Nemo-Instruct-2407` | `04d8a90549d23fc6bd7f642064003592df51e9b3` |

Target the existing stack of XGrammar **0.2.8**, PyTorch **2.9.0+cu128**, and Transformers **4.57.1**. Verify these versions in the selected RunPod image and record its digest before launch. Pin and record the installed LLGuidance version too. Use the runner’s strict deterministic profile with math SDPA and TF32 disabled. All four arms of a task–model pair use the same model, GPU, tokenizer, chat template, and software stack.

## Execution

1. **Use the same source task and schema in all four arms.** XGrammar, LLGuidance, and vanilla receive identical full-document prompts with the full original schema. Verify equality of their prompt token IDs within each pair. SchemaMason compiles that same schema and renders its own per-call questions. Start each document with fresh KV state and record KV reused across SchemaMason calls.
2. **Run SchemaMason.** Use the current fieldwise constructor, full local masks (mode 2), and the semantic-question interface. Proposed prompt bundle is the existing deterministic v3 bundle. Pin the exact constructor revision, prompt bundle, and execution policy before launch.
3. **Run XGrammar with jump-forward.** Select `xgrammar_any_order` with `any_order=True`, `strict_mode=False`, one compiler thread, fresh per-task compilation, and a fresh matcher. The forced-span path accepts each span in the matcher and feeds it through the model in a batch.
4. **Run strict LLGuidance.** Select `llguidance` with the runner’s strict schema translation and forced-span path enabled. Preserve compilation rejection as an outcome.
5. **Run vanilla unconstrained decoding.** Select `unconstrained` with the same schema-visible prompt and greedy settings. Generate without a grammar mask or forced spans.
6. **Rotate the four-arm order by task.** Use the model’s native context limit and a 300-second generation ceiling per attempt, shortened if the job’s administrative deadline is nearer. Record timeout, context exhaustion, and job interruption distinctly. Use one attempt per cell, with no retries, schema rewrites, or output repair.

## Timing

Use the following run labels and print their explicit boundaries on plots. The two measurements are timing windows on the same attempt.

| Measure | Timing boundary |
|---|---|
| **Warm · compilation to fulfillment** | With the model already loaded, start immediately before per-request schema compilation or preparation. Stop when the completed response is ready to return, including compile, link, request setup, generation, and final serialization. For vanilla, start at the equivalent request entry point and mark compilation not applicable. |
| **Cold · generation with static artifact** | Prepare the static artifact outside this window. Start generation with the artifact ready and document KV empty. End when the response is ready to return. Include prompt prefill, model calls, mask work, and document assembly. Vanilla uses the same generation boundary with no artifact. |

Record the wall-clock total directly for each window. Log granular durations for compilation, artifact linking or loading, request setup, prompt rendering and tokenization, prefill, time to first generated token, model decode, individual calls or holes, mask construction and application, runtime state updates, jump-forward proposal and forced-span prefill, and final serialization. Log evaluator validation and semantic scoring separately after fulfillment. For failed attempts, record elapsed time to the observed stop and the stage where it occurred.

Distinguish CPU wall time from GPU time. Use synchronized timestamps or GPU events for GPU breakdowns. Flag overlapping stages and avoid summing them into a wall-clock total. Label latency as instrumented and measure trace overhead in a smoke check.

## Token accounting and per-token traces

Report **input tokens and output tokens separately** for every task, model, and implementation. Record both per-call counts and per-task totals.

- **Input.** Save the logical prompt length and the number of tokens actually processed during prefill or appended to model context. Record cached or reused prefix tokens separately. Sum actual model input work across calls so reused prefixes are visible. Break out forced-span prefill and previously generated tokens fed back into context so they are identifiable in the input total.
- **Output.** Distinguish model-selected output tokens, jump-forward or deterministically forced tokens, and constructor-emitted structure. Log EOS separately. Also tokenize the exact final returned JSON with the model tokenizer and report that document length separately from model-generated output. For failures, retain the partial token sequence and label it incomplete.
- **Call trace.** Keep the exact prompt text and token IDs, output text and token IDs in order, call and hole identifiers, token offsets, timestamps, and finish reason. Label each output token or span by origin and retain mappings from forced spans to their output offsets. Preserve intermediate SchemaMason answers as well as the final document.

### Probability mass removed by masking

At every logits-bearing generation step, compute removed mass as the sum of the **pre-mask softmax probabilities** of tokens disallowed by the effective mask. Use raw-logit softmax for greedy decoding. Record the emitted token ID, pre-mask argmax ID and whether it was blocked, the allowed-token count, and a mask reference or fingerprint alongside the mass.

- **SchemaMason, XGrammar, and LLGuidance.** Record the effective mask where logits were evaluated, indexed by call and token position. Annotate every forced or constructor-emitted position that bypasses logits as **not applicable**, with its origin. Do not infer mass for those positions.
- **Vanilla.** Record **zero** removed grammar-mask mass at each logits-bearing output position because no grammar mask is applied.
- **Aggregation.** Preserve the raw per-position values. Report their mean, tail percentiles, and number of measured positions separately from forced or emitted positions. Total removed mass across positions measures cumulative mask pressure across those steps. It does not represent a single probability.

## Scoring and reporting

| Measure | Rule |
|---|---|
| **Schema-valid completion** | Require a completed response that parses as standalone JSON with no duplicate keys and passes the independent JSON Schema validator on the original schema. Keep malformed JSON and schema violations distinct. |
| **Semantic pass** | Use `revised60-facts-v1` for both arms. Score source-grounded facts, identifiers, literals, and task-relevant ordering. Exclude the designated free-form prose fields from semantic scoring. Their schema requirements still apply. An interpretable completed response can receive a semantic verdict independently of schema conformance. |
| **Needs review** | Keep ambiguous automatic verdicts visible. When reviewed, use source evidence and the same rubric across arms. Report adjudicated and automatic results separately. Preserve genuinely unresolved cases. |
| **Joint pass** | The same attempt must pass both schema validation and semantic scoring. |

Report counts and rates **per model and arm over all 60 scheduled tasks**, with compiler rejection, timeout, context exhaustion, runtime error, and cells unfinished at job termination visible. Report pairwise differences only where the two relevant arms have records and disclose the paired denominator. Save raw trace paths, method and model identities, and pod ID and worker result directories alongside the aggregate tables. Produce four model-specific headline panels. Within each model, show all four methods and separate schema-valid completion, semantic pass, and joint pass.

## Determinism and launch handoff

The local comparison entry point is `python -m implementation.prompt_optimization_tacc`. For each of the four pinned models, use these explicit common arguments alongside the model, output directory, source revision, and approved session deadline.

```text
--stage compare
--systems ours xgrammar_any_order llguidance unconstrained
--strict-determinism
--seed 0
--repetitions 1
--weight-precision bf16
--schema-context omit
--semantic-scoring revised60-facts-v1
--template experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json
--tasks experiments/specs/revised_semantic60/tasks.json
--split experiments/specs/revised_semantic60/split.json
--generation-seconds 300
```

`compare` uses greedy decoding with sampling disabled and reasoning off. The schema-context flag controls SchemaMason’s question interface. The three whole-document baselines still receive the full schema. Verify the run manifest and first traces record those settings. Use paired GPU and software settings within each model.

| Frozen input | SHA-256 |
|---|---|
| `experiments/specs/revised_semantic60/tasks.json` | `2a2669c5cfb0a260903434c94666a297b1413b666fb97fcb7680ff8740f65843` |
| `experiments/specs/revised_semantic60/split.json` | `731e74dba6d945a6a353a1f0210fc6e42509d06376c6fbe495373fb79d74dc89` |

All 60 reference instances passed schema and semantic checks. All four model configurations passed a local dry run. The runner changes and manifests are in the local checkout, and the Git directory blocked committing them. Transfer the actual checkout files and record their hashes since the Git revision alone does not capture those changes.

Before starting billing, verify that the managed RunPod lifecycle guard can connect, write its state, and enforce the approved deadline. The existing guard profile was last observed targeting A100s with a four-hour limit. Configure and verify **four L40S GPUs and a three-hour limit** while keeping the guard active and following its creation confirmation. The previous chat could not resolve the RunPod API or write the guard state. No instance was started.

On the GPU smoke run, verify prompt equality across the three whole-document baselines, strict deterministic settings, the revised scorer, jump-forward for both grammar baselines, separate timing windows, separate input and output counts, and a trace event for every output position. The current runner provides several of these measurements. Full telemetry coverage and the exact image digest still need verification before scaling. Sync raw artifacts back to the Mac before analysis.
