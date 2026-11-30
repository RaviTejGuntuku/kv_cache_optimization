# Cumulative context audit after reference-metadata repair

CPU-only audit, 2026-11-29. Source traces: `experiments/results/20261129_original60_semantic_maps/evaluations/`. Repaired lowerer: commit `d01f2ea14`. Tokenizer: Qwen/Qwen3-8B, pinned revision `b968826d9c46dd6066d109eabc6255188de91218`, loaded locally.

**Historical audit of d01f2ea14, superseded by the concise recovery result below. Do not deploy that repair unchanged under the current 32,768-token window:** B-kb_899_Normalized exceeds it on the saved execution path. Per-question compactness did not prevent cumulative conversation growth.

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

## Follow-up: concise annotation recovery only

The revised lowerer restores only a missing reference-resolved description, using its deterministic leading sentence as a local gloss. It no longer replaces the existing packet source-schema projection. Existing packet descriptions, native masks, original context, and source-schema fields remain unchanged. The full original description remains in initial schema context.

Sentence boundaries require punctuation followed by whitespace and an uppercase letter. Dotted identifiers, initials, and common abbreviations are not split at that position. A blank line explicitly ends the leading paragraph; a single line break does not. This is a prompt-annotation convention, **not** a compiler feature limit, token cutoff, runtime truncation, or model-generated summary.

The same pinned tokenizer replay again covers **58 cases / 1,065 calls**, with **zero unchanged-input token-ID mismatches**. No saved path exceeds 32,768 tokens:

| Task | Original maximum input | Concise repair maximum input | Growth | Input + saved output |
|---|---:|---:|---:|---:|
| B-kb_899_Normalized | 29,453 | 30,962 | 1,509 | 30,964 |
| B-kb_859_Normalized | 23,836 | 24,862 | 1,026 | 24,864 |
| B-kb_97_Normalized | 21,696 | 22,635 | 939 | 22,637 |
| B-kb_95_Normalized | 19,735 | 20,413 | 678 | 20,415 |
| B-kb_1095_Normalized | 19,701 | 20,173 | 472 | 20,175 |
| B-kb_1028_Normalized | 18,258 | 18,740 | 482 | 18,742 |
| B-kb_159_Normalized | 13,799 | 14,236 | 437 | 14,238 |

B899 now peaks at **30,964 tokens including its saved output**, leaving **1,804 tokens** below the 32,768 window on this exact trace. This removes the demonstrated replay overflow; it does not guarantee a fresh run follows the same path or fits. No GPU deployment occurred during this audit.

Validation: **29 CPU tests passed** across semantic lowering and generation, including saved B159/B859 requests, preserved mask decisions, unchanged direct descriptions, full description retained in initial context, reference scope/siblings, and sentence/paragraph boundary behavior.
