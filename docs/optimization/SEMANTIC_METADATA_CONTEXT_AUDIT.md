# Cumulative context audit after reference-metadata repair

CPU-only audit, 2026-11-29. Source traces: `experiments/results/20261129_original60_semantic_maps/evaluations/`. Repaired lowerer: commit `d01f2ea14`. Tokenizer: Qwen/Qwen3-8B, pinned revision `b968826d9c46dd6066d109eabc6255188de91218`, loaded locally.

**Do not deploy this repair unchanged under the current 32,768-token window:** B-kb_899_Normalized exceeds it on the saved execution path. Per-question compactness did not prevent cumulative conversation growth.

## Exact replay method

- Replayed all 58 generated cases, totaling 1,065 saved model calls. The two policy rejections have no generation chain.
- Retained original system/context messages, every sampled answer token ID, and every accepted-choice acknowledgment. Replaced only the corresponding rendered question using the repaired lowerer. No expected answers or reference documents were supplied.
- Used the production `append_prompt_ids` function with reasoning disabled. Earlier sampled tokens remain unchanged; the suffix is tokenized with the actual tokenizer exactly as in production.
- As a control, replayed unchanged questions first: **zero token-ID mismatches across all 1,065 calls** against saved `call.input_ids`.
- Reported both maximum input context and maximum input plus that call’s saved output, including its stop token. No hypothetical future output reservation is added.

## Largest replay contexts

| Task | Calls | Original maximum input | Repaired maximum input | Growth | Repaired input + saved output |
|---|---:|---:|---:|---:|---:|
| B-kb_899_Normalized | 99 | 29,453 | 36,047 | 6,594 | 36,049 |
| B-kb_859_Normalized | 83 | 23,836 | 29,079 | 5,243 | 29,081 |
| B-kb_97_Normalized | 61 | 21,696 | 25,260 | 3,564 | 25,262 |
| B-kb_95_Normalized | 49 | 19,735 | 22,703 | 2,968 | 22,705 |
| B-kb_1095_Normalized | 59 | 19,701 | 20,837 | 1,136 | 20,839 |
| B-kb_1028_Normalized | 52 | 18,258 | 20,527 | 2,269 | 20,529 |
| B-kb_159_Normalized | 28 | 13,799 | 15,989 | 2,190 | 15,991 |
| B-o60293 | 37 | 13,637 | 13,637 | 0 | 13,639 |

Exactly **one** saved case exceeds 32,768: B899. B859 remains below the window, but its 5,243-token increase leaves less room for different future answers.

## Limits and decision

This is a **saved-trace replay estimate**, not a universal context bound or a prediction that a new model run follows the same choices. Different inclusion decisions, array lengths, or answer text can change context usage in either direction. The replay demonstrates a concrete overflow risk; passing it would not guarantee a future run fits.

The deployment decision should remain pending. The repair restores real missing descriptions but may repeat long metadata across many questions. Possible follow-up investigation: retain field semantics while avoiding redundant descriptions already supplied for the same schema position, with an explicit reference to earlier context. That would be a separately tested interface change, not a truncation rule, and would need to handle repeated array items and branch-specific meanings correctly. No such change is implemented here.

No context truncation, schema cutoff, mask relaxation, model-window change, production edit, or GPU run occurred during this audit. Raw temporary replay rows are available locally at `/tmp/metadata_context_results.json`; the full reproducible inputs are the versioned lowerer, saved call traces, pinned tokenizer, and production append algorithm described above.
