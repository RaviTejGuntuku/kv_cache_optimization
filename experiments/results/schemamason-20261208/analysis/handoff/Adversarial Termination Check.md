# CPU adversarial termination check — December 8, 2026

## Result

**All eight historical context-exhaustion configurations reject before execution. The historical timeout configuration also rejects.** No GPU, LLM weights, or model inference were used. Rejected cases make zero adversarial-selector calls: the required AOT admission refusal preempts token selection.

This run uses the actual pinned `mistralai/Mistral-7B-Instruct-v0.3` tokenizer and full decoded vocabulary, production compilation, linking, generation entry point and masks. Revision: `c170c708c41dac9275d15a8fff4eca08d52bab71`. Context window: 32,768. Original v3 prompt bundle and completion policy retained (4096 value bytes; 16 items/properties; 128 key bytes; 128 recursive calls; depth 3). This replaces the earlier byte-reference preparation *as stronger regression evidence*, not as a change to the historical GPU dataset.

| Case | Original failure | CPU outcome | Selector calls |
|---|---|---|---:|
| B-kb_899_Normalized | context_exhaustion | AOT rejection | 0 |
| B-kb_831_Normalized | context_exhaustion | AOT rejection | 0 |
| T11 | context_exhaustion | AOT rejection | 0 |
| T19 | context_exhaustion | AOT rejection | 0 |
| B-kb_97_Normalized | context_exhaustion | AOT rejection | 0 |
| B-kb_95_Normalized | context_exhaustion | AOT rejection | 0 |
| B-kb_859_Normalized | timeout | AOT rejection | 0 |
| B-kb_1028_Normalized | context_exhaustion | AOT rejection | 0 |
| B-kb_47_Normalized | context_exhaustion | AOT rejection | 0 |

## Admitted adversarial control

A separate bounded string schema (minLength 1, maxLength 12) is admitted under the same Mistral tokenizer, 32,768-token context, original completion policy and v3 renderer. The selector prefers single-byte extension, repetition and whitespace, gives EOS the lowest score, and refuses to select EOS while any non-EOS continuation is legal. Every selected token passes through the production mask and accept operation. It asserts the complete hole reservation fits the context and fails if the hole budget expires without EOS or the mask has no feasible continuation.

The result is `"aaaaaaaaaaaa"`: one hole, **15 selected tokens**, normal EOS, and independent final schema validation. Input length is 335 tokens; the conservative admission bound is 25,518. The selector extended to the string limit before closure/EOS became compulsory. This demonstrates an admitted request terminating despite EOS resistance; it is not an exhaustive adversary over every branch.

## Bound correction found during this check

The first two CPU development checks refused even the positive control. No model tokens were selected. This exposed excessive static-prompt accounting: the whole renderer was counted twice, and every numeric constant in the artifact was added to each question. The final `preserved-local-context-v3` bound charges each renderer literal once, retains a separate allowance for the packet instruction that can appear twice, and bounds the extra numeric fields by their maximum width. Repeated menus/exclusions remain separately bounded. No prompt or allowed model choice changed.

The failed control checks remain under `schemamason-adversarial-termination-20261208` and `schemamason-adversarial-termination-v2-20261208`; the completed final check is `schemamason-adversarial-termination-v3-20261208`. These are CPU development checks, not GPU retries. The bound is still very conservative; refusal does not prove unsatisfiability or that no useful answer fits.

## Termination contract and timeout interpretation

The required headline is: **admit a concrete request only when every permitted execution has a finite, schema-valid completion within its declared token/context limits; otherwise reject before execution.** Compiling a reusable schema alone is not acceptance of a request with a particular source, tokenizer and context window.

An accepted request ending at a timeout is incomplete and cannot be presented as a successful guaranteed termination. The original timeout is retained as an incomplete outcome. This configuration now fails admission on CPU, so the corrected path never starts it. We do not justify it by renaming the deadline or dropping the row.

The static termination argument must combine a finite bound on holes, finite per-hole token/byte budgets, and preservation of a feasible schema-valid continuation after every allowed action. A time limit alone does not supply any of those properties. Completion under a progressing backend is different from a guaranteed number of wall-clock seconds; a hard time SLA would additionally require a certified backend execution-time bound or refusal of that SLA.

**These nine refusals and the admitted control pass the requested regression; the universal guarantee is not fully proved.** The remaining obligation is an inductive argument over all supported compiler/runtime transitions and permitted choices, not merely successful examples. The audit retains `contract_established=false`. Tightening the conservative context envelope and measuring admission coverage also remain work.

## Verification and reproduction

56 targeted context/runner tests passed. Code commit: `38478d672`. Final artifacts include all certificates, exact control token IDs, vocabulary identity, source hashes and logs. Reproduce from the repository root with the pinned tokenizer cached:

```sh
PYTHONPATH=. .venv-grammar/bin/python experiments/analysis/schemamason_adversarial_termination.py --output /tmp/schemamason-adversarial-new
```

The destination must not exist. No GPU provisioning occurs. Original 960-cell scores, raw outputs and latency measurements are unchanged.
