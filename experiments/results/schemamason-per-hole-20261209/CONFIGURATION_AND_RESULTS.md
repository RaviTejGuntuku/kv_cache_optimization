# Per-hole token admission repair — December 9, 2026

Authorized scope: local token-selector stress tests, then reprovision GPUs and rerun previously refused SchemaMason requests. Preserve conservative pre-generation admission. Do not mix this cohort into the earlier 480-cell configuration without labeling the changed generation policy.

## Changes

JSON Pointer token caps are passed through preparation, certificate feasibility checks, context reservation, runtime scalar/local/literal masks, serialization, and GPU runner manifests. Caps include EOS. Default maximum is 512 tokens; source-declared scalar fields receive 128, numeric fields 32, with alternative declarations merged conservatively by maximum. Dynamic/unknown paths retain the default. These are explicit generation-domain limits, not byte budgets, and may change generated outputs relative to the old 4096-token policy. Schema constraints and prompt text are not changed.

Static prompt accounting now retains shared source paths. All retained path variants are rendered and bounded, rather than choosing one exemplar. The compact DAG falls back to the old sound generic envelope when a path is dynamic or when enumerating more than 64 source paths would defeat the optimization; the path set is never truncated and no schema is rejected merely by that optimization threshold. Root branch menus are rendered conservatively under both encodings. Nested dynamic branch metadata retains generic bounds.

## Validation so far

65 targeted tests pass. Three previously rejected requests (M-eval-277, M-eval-283, T12) admit at approximately 10–13k tokens using pinned Qwen tokenization. Both EOS-resistant and seeded random preference selectors complete all three with schema-valid output on Qwen8. Full CPU admission sweeps and Qwen4 adversarial checks are in progress. No claim that all open-object schemas fit: local token limits alone do not bound the number of possible field-navigation interactions.

## GPU plan

Two models, one Secure A100 80GB per model if existing pods can restart: Qwen3-8B and Qwen3-4B, same immutable revisions as the prior cohort. Strict determinism, BF16, greedy seed 0, reasoning disabled, math SDPA, TF32 disabled. One attempt per cell. Rerun SchemaMason only on all 60 tasks: 52 previously refused plus eight admitted controls per model. Existing baseline measurements remain separate and unchanged. Synthetic GPU smoke and the three newly admitted pilot tasks must pass before the remainder. Target under one hour, live-price checks before billing. Results and raw traces are synced to this Mac before analysis. Stop each GPU when complete.

## Native enforcement correction caught by adversarial testing

The extended seeded-random selector exposed a bug in the initial per-hole patch, before GPU measurements: M-eval-290 /penicillium_species OPTIONAL_VALUE had a 128-token Python limit but the C++ local frontier still reserved the global 512. It admitted leading whitespace beyond the per-hole allowance. Both tokenizer reproductions are retained in stress/ and detailed reproduction in stress-debug/. This is not a historical model failure.

C++ now loads and validates the same JSON Pointer caps from completion_token_policy and initializes every local frontier with its own cap. Python verifies native remaining_tokens equals its own counter on every mask request. A new whitespace regression reproduces a smaller optional-hole cap under a larger global limit and requires EOS within the local cap. 66 tests pass. Both GPU supervisors were SIGSTOP-paused during setup, before smoke or measured cells, while their setup children finish. A fresh supervisor/source revision will run after patched Linux runtime build and local adversarial validation.

Both full CPU sweeps completed: 13 admitted, 40 context refused, seven AOT/preparation refused per model. All eight original admitted tasks remain admitted. Recovered tasks: M-eval-277, M-eval-283, M-eval-290, M-eval-293, T12. This fixes five of 45 context refusals per model; it does not meet the aspirational majority-acceptance target. Open-object path explosion and nested generic bounds remain unresolved.

2026-12-09 14:30 Central: all 20 native-fixed adversarial checks passed, 66 regressions passed, both full CPU sweeps complete. Both pods rebuilt the native patch successfully. Paused setup supervisors were replaced before any GPU smoke or measured cell; measurement source revision ac67b3785. Synthetic smoke and three-task pilots now running. Full release remains held for local review.

GPU generation pilots passed on both models: all three recovered tasks produced schema-valid and semantically valid outputs on each model. Pilot files SHA256-verified on Mac; gpu-pilot-verification.json records counts. HOLD_FULL_RUN removed after verification. Remaining 57 SchemaMason tasks/model released, no repeated pilot cells.

## USER STOPPED — 2026-12-09 14:36 Central

User explicitly requested stopping work. Both experiment pods confirmed EXITED: rt6slyqmjwdsl3 (Qwen8) and 7y0m7my24649mc (Qwen4). Compute billing ended; disks retained. Both final guard syncs verified zero remaining differences. Final copies under experiments/results/schemamason-per-hole-20261209/raw/<model>/<pod>/__remote_paths/workspace/schemamason-per-hole/results/. Monitor stopped; local stress work stopped/finished. This rerun is INCOMPLETE: three GPU pilot tasks/model passed, but control M-eval-140 exposed LOCAL_TOKEN_BUDGET_MISMATCH and workers were halted. Do not claim this repair fully validated or merge the partial run into the completed 480-cell cohort. No further investigation, provisioning, or reruns authorized by the stop request. See USER_STOPPED.json.
