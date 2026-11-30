# Frozen short-context diagnostic pilot

The 12 task IDs and three variants in `manifest.json` are fixed **before any new pilot outputs**. Every schema, source prompt and reference is read unchanged from `experiments/specs/feature_coverage60_candidate/tasks.json`; its raw-file SHA256 must equal `0b1a81ad582e311bfb432f8bc1215f811427fed7e026161891f0c5f6ac44b295`, matching the existing feature60 runner's `TASK_SHA`.

This is a deliberately diagnostic subset, not a representative benchmark estimate. It combines historical Mistral context-exhaustion/open-object cases (M255, M291, B899, o83838) with conditional, list, value, nested extraction and ordinary configuration controls. M219 tests the interaction between short source answers and a minimum-length string requirement. Individual rationales are frozen with each task. Do not substitute tasks after seeing new results.

## Fixed execution matrix

- `short-sequential-omit`: shared initial source, sequential short questions, schema omitted from prompts.
- `short-independent-omit`: initial source plus current short question and explicit required dependencies, no prior question history, schema omitted.
- `short-independent-include`: same independent policy with schema included.

Only backend **`static-short-questions-v1`** participates. The separately implemented `compact-questions-v1` renderer remains a CPU-only candidate and must not be silently substituted.

Four models: Qwen3-8B BF16, Qwen3-14B BF16, Mistral-7B-Instruct-v0.3 BF16 and Mistral-Nemo-Instruct-2407 NF4. Reasoning off; greedy decoding; mask mode 2 with removed probability mass recorded per token. One execution per cell, no retries, no repeated measurements and no new baseline runs: **12 × 3 × 4 = 144 planned cells**. Model revisions and implementation hashes must accompany actual results.

Keep the existing completion configuration: 4096 value bytes, 16 items, 16 properties, 128 key bytes, 128 recursive calls and JSON depth 3. These are execution settings, not new schema-feature exclusions. The runner must perform CPU context admission before generation; refusal is an **execution-configuration rejection**, not a compiler-feature rejection, semantic failure or GPU timeout. No model call is made for a refused cell. Full sources and schema enforcement remain intact.

## Measurements and interpretation

Report admission outcomes separately from generation outcomes. For generated documents record schema validity, automatic semantic score and source-reviewed verdicts, runtime/context/deadline errors, prompt/answer tokens, question count, mask mass, preparation and generation timings. Preserve raw prompts and responses. Independent mode's dependency adequacy remains an experimental question; shorter prompts do not prove semantic preservation.

Historical results may supply paired correctness diagnostics only after verifying task/input/schema identities and disclosing model/precision/decoding/source-version differences. Do not treat historical timings as matched measurements. Preserve all expected failures, refusals and pending cells in denominators appropriate to the metric.

## Scheduling and authorization

No GPU session is authorized by this spec and no price or finish-time claim is made. A prospective two-hour single-GPU session may finish only part of the matrix; report the exact completed subset and pending cells rather than claiming a full matrix. Preserve fixed task/variant/model identities while staging the run. Do not automatically retry failed cells or provision additional capacity.
