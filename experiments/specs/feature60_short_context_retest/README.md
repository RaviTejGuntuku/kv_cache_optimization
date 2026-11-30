# Four-model short-context comparison

Prepared 2026-11-30 following the user's request to retest XGrammar versus ours.
No GPU session has started. This supersedes the proposed semantic-only pilot as
the next comparison, without modifying its frozen manifest or CPU results.

## Frozen matrix

Reuse all60 tasks and source/reference rubrics in
`experiments/specs/feature_coverage60_candidate/tasks.json`, SHA256
`0b1a81ad582e311bfb432f8bc1215f811427fed7e026161891f0c5f6ac44b295`.

- Qwen3-8B and Qwen3-14B BF16; Mistral7 Instruct v0.3 BF16; Mistral Nemo12B NF4.
  Preserve the pinned revisions in prompt_model_catalog.py.
- Ours: static-short-questions-v1, independent questions, full schema omitted,
  original source retained, bounded constructor state, mask2, context admission.
- XGrammar0.2.8: any_order=False, one compilation thread, forced-token/jump-forward
  execution through the existing audited adapter. Same model, precision and GPU
  as ours within each pair. This is not a claim about SGLang serving performance.
- Reasoning off, greedy, one execution per system/cache condition; no retries.
- Cold and in-memory artifact reuse; fresh document KV. Our independent mode reuses
  only the initial source prefix between holes. No disk-load performance claim.
- Existing execution policy unchanged:4096 value bytes,16 items,16 properties,
  128 key bytes,128 recursive calls, JSON depth3.
- 60 tasks x4 models x(2 constrained systems x2 cache conditions +1 unconstrained)
  =1,200 scheduled evaluations. Unconstrained uses no masks or schema compilation
  and runs once per task with the same source/schema prompt as XGrammar.
  All refusals/failures stay in the report. No post-result task substitutions.

## Measurements and acceptance

Report schema preparation, linking/setup/admission where instrumented, generation,
output latency excluding validation, validation separately, tokens, per-token
removed mask mass, and instrumented CPU/GPU memory. Forced spans without model
logits have no invented probability-mass measurement. Retain prompts and outputs.
Report automatic semantic validity with the same scoring and review uncertainties.

Primary tables distinguish schema/compiler rejection, request-configuration
refusal, accepted valid completion, invalid output, budget/context failure,
deadline and infrastructure interruption. Target valid completion for every
admitted request; early refusal is allowed but reduces admission coverage.
Matched successful-output timing must be accompanied by all-task outcomes.

Retain the historical300-second experimental observation cap. It is not a
compiler's completion guarantee: any cutoff is an incomplete result, not success.
Do not truncate sources, reduce hole limits, or retry to improve these counts.
The twelve-task CPU pilot found three oversized grouped holes on smaller-window
models; retain those refusals, and do not assume remaining48 admissions yet.

## Execution

Use a new result directory, leaving original feature60 results immutable:

```
python -m implementation.feature60_experiment --model MODEL --context-mode independent \
  --systems ours,xgrammar_ordered,unconstrained \
  --output NEW_MODEL_DIRECTORY --session-deadline UNIX_LEASE_DEADLINE \
  --container-digest PINNED_IMAGE_DIGEST
```

Start with --through-task 1 on each model in the same result directory. This
runs the first two frozen tasks as actual study cells while retaining the full
60-task manifest. Inspect admission, raw prompts, output validation, mask
instrumentation and timing before continuing without --through-task. Completed
cells are skipped; failed/interrupted cells are not retried. The staged run does
not emit GPU_FINISHED until the full schedule completes.

Use four matching48GB GPUs, one per model, if approved. Previous model blocks
recorded1.33h Qwen8,1.59h Qwen14,1.32h Mistral7 and1.68h Nemo in request latency.
Budget3–4h including setup, admission overhead and changed behavior; not a promised
finish time. Guards stay enabled, raw results sync to the Mac before analysis.
User approved four matching L40S GPUs at up to$2/GPU-hour for four hours on
2026-11-30, and added unconstrained. Preserve that lease; partial results remain
visible if1,200 evaluations do not finish. No extra session is authorized.

Local validation:104 focused tests passed;60-task dry run yields240 cells/model
and checks all60 reference rubrics. CPU evidence is not GPU validation.
