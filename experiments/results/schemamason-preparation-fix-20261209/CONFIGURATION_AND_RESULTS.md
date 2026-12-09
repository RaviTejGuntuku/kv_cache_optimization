# Preparation-fix rerun — December 9, 2026

Fresh 480-cell cohort: Qwen3-8B and Qwen3-4B, revised60, SchemaMason / XGrammar any_order=True jump-forward=True / LLGuidance / unconstrained. Same pins, BF16, strict deterministic algorithms, greedy seed 0, reasoning off, TF32 off, math SDPA. One measured attempt per cell in this new cohort; old partial results remain separate.

Limits remain TOKEN units: 4096 per hole including EOS; context headroom 8. No byte-budget refusal introduced. Exact histogram recurrence, integer serialization and registry-key copying optimized. See docs/optimization/PREPARATION_PERFORMANCE_FIX.md. Four CPU affected cases prepare in 16–25 seconds and reproduce the exact prior required_context_tokens; admitted control prepares in 2.94 seconds and retains 15971-token bound. Matched GPU-host performance validation pending.

Run all four-arm synthetic smoke gates on each pinned model before releasing that model's full schedule. Keep raw traces, refusal/failure/partial outcomes, compilation-inclusive and precompiled-generation timings. Sync incrementally to Mac; verify hashes before analysis. No early repetition detector is enabled by this fix.

User explicitly disabled automatic guards and accepted continued billing. Rerun has NO administrative session deadline; per-cell 300-second generation limit remains unchanged. Monitor syncs and reports only. Agent must manually stop pods after work completes or on user request. Two p.m. is a desired delivery time, not an automatic stop. No completion ETA guaranteed.

Both old experiment pods were confirmed EXITED. Restart attempts failed host capacity. New provisioning pending; separate live-demo pod is unrelated and must not be modified. No new measured cells yet. Broader correctness gates remain 3/7.

## Fresh GPU cohort — 2026-12-09T12:13:31-06:00

Two Secure A100-SXM4-80GB pods allocated via maintained interactive CREATE: Qwen8 rt6slyqmjwdsl3 and Qwen4 7y0m7my24649mc, $2.19/hour each ($4.38/hour experiment total; separate demo excluded). Both new workers launched setup with no administrative deadline. Automatic guards/stops remain disabled per explicit user authorization accepting continued billing. Per-cell 300-second generation cap remains unchanged. No scheduled cells yet. Per-model release requires all synthetic GPU smoke gates plus five-schema preparation pilot: identical token bounds/admission decisions and each preparation under 120s. This performance threshold gates experiment scaling only; it never changes compiler admission or truncates compilation. Sync/status monitor active, PID in monitor.pid. Local raw roots raw/qwen8b and raw/qwen4b; remote results /workspace/schemamason-preparation-fix/results.

2026-12-09T12:25:56-06:00: both fresh A100 models passed GPU smoke and five-case preparation pilot; full 480-cell rerun released. Slow cases now 22–32s on GPU hosts, all token bounds/admission outcomes exact. Initial13 Qwen8 matched cells retain identical status/output/prompt+output IDs. 64 regressions pass. Pilot and initial completed rows SHA256-verified locally. Status-only monitor running; guards and administrative deadlines disabled by explicit user authorization. See schemamason-preparation-fix-20261209/VALIDATION.md.

## Final analysis — December 9, 2026

480/480 cells complete and verified; both experiment pods EXITED. Reproducible local report: analysis/RESULTS.md; browser dashboard: analysis/index.html; slide-ready PNG/SVG and all-graphs.pdf; all 480 cell records in analysis/cells.csv. SchemaMason: 8/60 valid outputs, 7/60 joint schema+semantic passes, 1 unresolved semantic score per model; 45 context refusals and 7 AOT/compiler refusals per model. Matched schema-valid precompiled speedup vs XGrammar: 1.484x (8B), 1.431x (4B), n=8 each; compilation-inclusive 0.792x / 0.771x (slower). One measurement per cell, no stability claim. CPU masking on M-eval-140 is 7.1–7.3s of a 14.7s request. Broader gates remain 3/7.
