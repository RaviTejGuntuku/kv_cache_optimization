# Per-hole token admission repair — December 9, 2026

Authorized scope: local token-selector stress tests, then reprovision GPUs and rerun previously refused SchemaMason requests. Preserve conservative pre-generation admission. Do not mix this cohort into the earlier 480-cell configuration without labeling the changed generation policy.

## Changes

JSON Pointer token caps are passed through preparation, certificate feasibility checks, context reservation, runtime scalar/local/literal masks, serialization, and GPU runner manifests. Caps include EOS. Default maximum is 512 tokens; source-declared scalar fields receive 128, numeric fields 32, with alternative declarations merged conservatively by maximum. Dynamic/unknown paths retain the default. These are explicit generation-domain limits, not byte budgets, and may change generated outputs relative to the old 4096-token policy. Schema constraints and prompt text are not changed.

Static prompt accounting now retains shared source paths. All retained path variants are rendered and bounded, rather than choosing one exemplar. The compact DAG falls back to the old sound generic envelope when a path is dynamic or when enumerating more than 64 source paths would defeat the optimization; the path set is never truncated and no schema is rejected merely by that optimization threshold. Root branch menus are rendered conservatively under both encodings. Nested dynamic branch metadata retains generic bounds.

## Validation so far

65 targeted tests pass. Three previously rejected requests (M-eval-277, M-eval-283, T12) admit at approximately 10–13k tokens using pinned Qwen tokenization. Both EOS-resistant and seeded random preference selectors complete all three with schema-valid output on Qwen8. Full CPU admission sweeps and Qwen4 adversarial checks are in progress. No claim that all open-object schemas fit: local token limits alone do not bound the number of possible field-navigation interactions.

## GPU plan

Two models, one Secure A100 80GB per model if existing pods can restart: Qwen3-8B and Qwen3-4B, same immutable revisions as the prior cohort. Strict determinism, BF16, greedy seed 0, reasoning disabled, math SDPA, TF32 disabled. One attempt per cell. Rerun SchemaMason only on all 60 tasks: 52 previously refused plus eight admitted controls per model. Existing baseline measurements remain separate and unchanged. Synthetic GPU smoke and the three newly admitted pilot tasks must pass before the remainder. Target under one hour, live-price checks before billing. Results and raw traces are synced to this Mac before analysis. Stop each GPU when complete.
