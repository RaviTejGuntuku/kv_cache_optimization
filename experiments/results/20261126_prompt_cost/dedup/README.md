# Local prompt context-limit diagnosis and lossless deduplication

The original local-prompt GPU ablation selected **1,124 array items**, not three. Three subsequent fields needed model choices; the byte-budget-constrained runtime supplied the remaining items deterministically. The following hash-function choice failed its context-limit check before inference.

CPU replay recovered 3,377 committed entries: individual leaves, their completed containing records, and the completed 1,124-item array. There were **zero internal `@schema` entries**. The 32,607-byte array was repeatedly represented at several levels, making the local prompt 69,303 tokens despite a 32,768-token context limit.

The revised optional local renderer omits a descendant value only when its exact JSON pointer resolves to an equal, same-type value inside a retained complete ancestor. Root and escaped pointers work; boolean/number distinctions, conflicts, absent paths, and nonvalue metadata remain. No values are truncated, no count bounds change, and no default full renderer changes.

| Replayed failed prompt | Input tokens |
|---|---:|
| Original local ablation | 69,303 |
| Local with lossless committed-value deduplication | 10,810 |

The latter fits the 32,768-token context with the 1,024-token hole reservation. This does **not** establish successful generation or unchanged model choices. The original failed ablation remains evidence; a separately labeled GPU rerun is needed.

`replay.py` recovers the next packet using the saved model wires and the local native runtime. `measure.py` compares the original renderer from commit `2f0049ac` with the revised renderer using the local Qwen chat template/tokenizer. `counts.json` records identities and counts; both prompts and the complete packet are retained. The CPU replay is diagnostic, not an exact binary-identical GPU execution.
