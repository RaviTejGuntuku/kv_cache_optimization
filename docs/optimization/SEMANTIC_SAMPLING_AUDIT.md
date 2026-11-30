# Semantic sampling audit

Read-only inspection of the corrected semantic-question cohort, the active semantic-map manifest, historical targeted60 manifests, and sampler code. No configuration changes or GPU runs.

## Exact current configuration

Both new manifests and historical `20261129_targeted60_l40s/shard-0/manifest.json` record:

```json
{"do_sample":true,"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":null}
```

Model: Qwen/Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`; reasoning off; seed0. Historical study has three repetitions; new cohorts one. These are matching sampler settings, **not** matched prompts, random trajectories, or timing conditions.

Execution order in `structured_generation_session.py`: clone logits → apply engine mask → divide by temperature → top-k → top-p → multinomial draw. `do_sample=False` instead takes argmax of the **masked** logits. Mask constraints remain enforced in either case. The sampler currently does not apply a min-p filter; its configured value is null.

`resident_experiment.evaluate` calls `backend.seed_phase(seed)` once at the start of each document. This resets Python, NumPy, PyTorch and CUDA RNGs. There is **no per-hole reseeding** in the semantic-question generation loop. Each sampled token, including an EOS selection, consumes the document's RNG stream. Changing earlier answers, tokenization, hole count, or deterministic spans changes which random draws reach later decisions.

Historical `targeted60_experiment` also passes the same seed0 for every repetition/cache condition. Those repetitions are timing repeats, not three independent semantic seeds. Reproducible seeds do not guarantee bit-identical results across hardware/kernels, nor make different systems draw comparable semantic decisions.

## What the saved traces can establish

Completed semantic-question raw cohort: **1,075 model calls / 6,056 masked token steps**.

| Mask path | Calls | Steps | Raw argmax and chosen token IDs both saved? |
|---|---:|---:|---|
| Stable semantic indices | 373 | 746 | No: removed mass and argmax-blocked flag only |
| Prepared DFA | 236 | 1,428 | No |
| Prepared count | 36 | 73 | No |
| Prepared string | 97 | 875 | No |
| Local constructor | 333 | 2,934 | Yes |

The local constructor logs `argmax_token`, `argmax_blocked`, chosen `token`, and removed mass. Six of its2,934 steps sampled a different token while the raw argmax was allowed. Examples: M272 complications step14; M219 notes_ref steps7/10; B-kb_451 servicePort step0. This demonstrates that stochastic choice changes some decisions. It **does not** show that the alternative argmax was factually correct, or even strictly higher probability if logits tied.

For the category-index path, the chosen index can be decoded from the saved answer, but the argmax token ID is absent. `argmax_blocked=false` means some maximum-probability token survived masking; it does **not** prove the model selected that token. Consequently we cannot diagnose a wrong category as “the model preferred the wrong category” merely from this flag, and cannot count how many wrong category decisions greedy would repair from current logs.

No full logits, chosen-token probabilities, or probability margins are retained. Removed mass is measured before top-k/top-p on a temperature-scaled distribution. It measures intervention by the mask, not semantic confidence or factual truth. Low removed mass does not imply a correct answer; high removed mass does not imply the mask is wrong.

## Is a greedy ablation worthwhile?

**Yes: a separate, controlled ablation is meaningful.** It asks whether stochastic selection adds factual errors to deterministic semantic questions. It is not a proposed relaxation of masks and not a promise of improvement.

Two distinct designs must not be conflated:

1. **Greedy for all answer holes:** set do_sample=false while keeping model, prompts, compilation, constraints, context policy, and limits fixed. This is the simplest interpretable interface-wide comparison.
2. **Greedy only for semantic categories/presence decisions:** keep scalar/list generation sampled, change finite decisions only. This isolates category selection more closely but requires per-hole sampling selection and a declared policy for counts. It still changes later RNG consumption and model context, so later answers are not paired counterfactual samples.

The current integration uses one session configuration across holes; it does not yet expose the second policy. Do not imply that setting temperature to zero is the implementation: the existing sampler has an explicit do_sample=false path and the sampled path divides by temperature.

For the first ablation, preserve the frozen task list and record a separate cohort; report task-level repaired/regressed/stable outcomes for both schema conformance and source-reviewed semantics. Do not select only tasks expected to improve. Greedy decoding can still choose wrong categories, prematurely stop lists, omit optional facts, or confidently invent values.

Before a stronger causal analysis, add the selected and raw/masked argmax IDs consistently to **all** mask paths, with probability/margin measurements only if their collection cost is reported. A category may span multiple tokens; greedy token choice is not necessarily the most probable complete category string.

## Fair comparison boundary

A new greedy-ours result may be compared descriptively with frozen sampled baselines, but that changes both interface and decoding policy. Label it an internal ablation, not evidence that the architecture alone beats baselines. For a final comparative claim, rerun relevant baselines with matching greedy/sampled policies on the same model/task cohort and preserve original results. Neither matched sampler settings nor repeated seed0 executions establish an advantage by themselves.

No scores or configurations were changed by this audit.
