# AOT context overflow: cause, fix and evidence

## What happened

The frozen four-model experiment prepared bounded schemas and bounded each local answer, but did **not** run request-level, whole-conversation context admission. The original comparison manifest explicitly recorded `typed-context-certificate-not-established`. `resident_experiment.evaluate` forwarded `context_mode=None`, and generation consequently reported `full_hole_reservation=False`.

A bounded answer is insufficient: source/task text, chat framing, all preceding answers, follow-up questions, option menus and acknowledgments also consume the model's context. The Mistral-7B run reached 179–259 local calls in the eight affected cases and input lengths of 32,576–32,765 tokens near its 32,768-token window. This was an omitted admission check, not evidence that whitespace alone caused these failures. The earlier short-prompt admission backend could not simply be enabled: it used different prompts.

## Implemented repair

The resident semantic-question experiment path now defaults to `context_mode='preserve'`. A new admission implementation supports the unchanged deterministic-local-v3/v4 English renderer with schema context omitted. It runs before the native execution session and before any model call. The comparison manifest records the new admission mode.

The typed execution plan bounds the number and size of holes. Sequential costs add, alternatives take their maximum, and bounded repetitions multiply. The renderer envelope accounts for paths, metadata, constraints, options, dynamic exclusions, acknowledgments and audited tokenizer/chat framing. The check reserves the initial prefix plus the maximum cumulative interaction cost, including complete answer allowances. It rejects unless this conservative upper bound is strictly below the supplied context window. Runtime checks detect violations of the admitted bound.

An insufficient window produces a row with `execution_configuration_rejection` (exception status `execution_configuration_rejected`) / `CONTEXT_COMPLETION_UNCERTIFIED`, stores the certificate and records `generation_ran=False`. Accepted requests retain the original prompts, tokenization, masks, choices and greedy settings; no source truncation, smaller completion policy or output repair was introduced.

## Eight historical cases

CPU-only regression using the exact pinned Mistral-7B tokenizer (`c170c708c41dac9275d15a8fff4eca08d52bab71`), original v3 template and original completion policy: max value bytes 4096, items 16, properties 16, key bytes 128, recursive calls 128, JSON depth 3. Preparation uses the byte-reference vocabulary; admission uses the actual pinned model tokenizer. No model weights or GPU generation are involved.

All eight now reject before generation with the original 32,768-token window:

| Task | Conservative upper bound, tokens | Outcome |
|---|---:|---|
| B-kb_899_Normalized | 4,405,499,449,119,736,086,365 | Rejected before generation |
| B-kb_831_Normalized | 14,405,399,277,854,508 | Rejected before generation |
| T11 | 90,031,236,743,529,569 | Rejected before generation |
| T19 | 1,742,997,762,508,442,247 | Rejected before generation |
| B-kb_97_Normalized | 106,056,221,824,134,343,719,886 | Rejected before generation |
| B-kb_95_Normalized | 106,056,221,823,720,428,979,694 | Rejected before generation |
| B-kb_1028_Normalized | 373,469,569,711,009,840,428 | Rejected before generation |
| B-kb_47_Normalized | 129,651,531,688,246,415 | Rejected before generation |

These enormous bounds are **sufficient bounds, not minimum required context**. Nested open structures and fieldwise constructor bounds cause substantial overestimation. Refusal means the current checker cannot certify every permitted execution under this configuration; it does not prove no useful answer fits. Tightening these bounds without pruning legal choices is necessary to improve admission coverage. Coverage over the other 52 tasks has not been measured in this regression.

## Verification and limits

Targeted tests cover admission boundaries; rejection before native/model execution; identical prompt IDs, output IDs, masks and acknowledgments with admission on/off; Unicode paths, numeric constraints, dynamic keys and unique records; and a completion-resistant filler. **56 targeted context/runner tests passed** (16.995 seconds on this Mac). The test log is included with the CPU regression evidence. Implementation commit: `9ec93b66b`. The eight CPU certificates are saved separately under `experiments/results/schemamason-context-admission-20261208`.

This fixes the missing check in the experiment runner. The low-level research generation API still supports `context_mode=None` for historical reproduction; that path is explicitly uncertified and must not be advertised as request admission. Other renderers/configurations require their own supported admission backend. The bound implementation and adversarial tests are regression evidence, **not a machine-checked universal proof** of compiler/runtime correctness.

A token bound cannot guarantee a wall-clock deadline if backend progress stalls or is slow. The original Mistral timeout remains an incomplete result; it is not converted to success. CPU admission results do not replace the eight original GPU rows, and the frozen 960-cell scores/latencies remain unchanged.
