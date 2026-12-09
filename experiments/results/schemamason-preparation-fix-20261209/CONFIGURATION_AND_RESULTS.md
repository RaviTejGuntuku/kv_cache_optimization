# Preparation-fix rerun — December 9, 2026

Fresh 480-cell cohort: Qwen3-8B and Qwen3-4B, revised60, SchemaMason / XGrammar any_order=True jump-forward=True / LLGuidance / unconstrained. Same pins, BF16, strict deterministic algorithms, greedy seed 0, reasoning off, TF32 off, math SDPA. One measured attempt per cell in this new cohort; old partial results remain separate.

Limits remain TOKEN units: 4096 per hole including EOS; context headroom 8. No byte-budget refusal introduced. Exact histogram recurrence, integer serialization and registry-key copying optimized. See docs/optimization/PREPARATION_PERFORMANCE_FIX.md. Four CPU affected cases prepare in 16–25 seconds and reproduce the exact prior required_context_tokens; admitted control prepares in 2.94 seconds and retains 15971-token bound. Matched GPU-host performance validation pending.

Run all four-arm synthetic smoke gates on each pinned model before releasing that model's full schedule. Keep raw traces, refusal/failure/partial outcomes, compilation-inclusive and precompiled-generation timings. Sync incrementally to Mac; verify hashes before analysis. No early repetition detector is enabled by this fix.

User explicitly disabled automatic guards and accepted continued billing. Rerun has NO administrative session deadline; per-cell 300-second generation limit remains unchanged. Monitor syncs and reports only. Agent must manually stop pods after work completes or on user request. Two p.m. is a desired delivery time, not an automatic stop. No completion ETA guaranteed.

Both old experiment pods were confirmed EXITED. Restart attempts failed host capacity. New provisioning pending; separate live-demo pod is unrelated and must not be modified. No new measured cells yet. Broader correctness gates remain 3/7.
