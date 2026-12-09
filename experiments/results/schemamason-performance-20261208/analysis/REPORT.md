# Matched GPU performance pilot — final result

120/120 measured requests completed with schema-valid JSON. All prompt/output token sequences and serialized outputs are identical across versions, regimes and repetitions. Five repetitions per task/version/regime; maximum per-cell CV 2.35%, so no extension to ten was needed. Model: pinned Mistral Nemo, BF16, one L40S, strict deterministic greedy decoding, seed 0, reasoning off.

| End-to-end regime | Control mean | Optimized mean | Mean latency reduction | Control pooled median | Optimized pooled median |
|---|---:|---:|---:|---:|---:|
| compile_included | 8.118s | 7.909s | 2.6% | 6.086s | 5.868s |
| precompiled | 4.649s | 4.426s | 4.8% | 4.145s | 3.930s |

Each pooled value covers 30 timed requests (six tasks × five repetitions). Per-task means, medians and dispersion are below. The predeclared primary metric is different: median of the six task-level precompiled median-speedup ratios, **1.0293×** (2.9% speedup). Its paired-task bootstrap interval is [1.0240×, 1.1146×]; this describes this fixed pilot, not all schemas/models.

**No full rerun launched.** The primary metric missed the frozen 1.05× expansion threshold. Separately, the CPU coverage audit found the current admission bound far too restrictive: Qwen8, Qwen14 and Mistral7 each admit zero of the 60 original tasks (59 context refusals and the intended structural rejection); Nemo admits 14/60. Refusals cannot be counted as faster successful documents. The approximate historical cost of five repetitions in both regimes for the full experiment is $47.89 compute before setup/storage, exceeding the earlier $15.60 ceiling.

Next technical priority is a tighter, sound per-hole prompt/context envelope that avoids globally overcounting unrelated renderer text, schemas and menus while preserving every legal choice. The full suite needs a fresh CPU coverage audit before meaningful GPU scaling. This pilot does not resolve the universal termination proof obligation.

Both endpoints run through final schema validation. These are instrumented timings, including mask diagnostics and memory probes; they are not uninstrumented production latency. Compilation cache is disabled in the compile-included regime. The precompiled artifact is prepared outside the request timer, with fresh document KV. Unscored warm-ups/model loading and reference scoring are excluded.

Raw evidence: `raw/2wsht7gif0k1rr/__remote_paths/workspace/schemamason-perf/results/`. All 316 final files were SHA256-verified on the Mac; lifecycle sync also reported zero diffs for source and results. Pod 2wsht7gif0k1rr is confirmed EXITED; compute estimate is approximately $0.59 plus storage. The lifecycle guard remains enabled for stopped-pod cleanup. Failed pre-measurement setup/startup checks are retained and explained in `setup-verification.json` and `manifest-spec-fix.json`; they produced no measured attempts.

## Component observations

Across precompiled requests, mean host-mask time fell from 1.009s to 0.792s (21.4% lower). Mean GPU decode remained around 1.9s and prefill around 0.48s; request admission averaged 0.21s. Host and GPU regions overlap and must not be summed or subtracted as independent components. Every component observation is in `component-observations.csv`.

## Per-task observations

120 measured requests; all valid: True; trajectory mismatches: 0.

| Task | Regime | Version | n | Mean (s) | Median (s) | Std dev (s) | CV |
|---|---|---|---:|---:|---:|---:|---:|
| B-sp_266_Normalized | compile_included | control | 5 | 6.3598 | 6.3825 | 0.0647 | 1.0% |
| B-sp_266_Normalized | compile_included | optimized | 5 | 6.2743 | 6.2908 | 0.0761 | 1.2% |
| B-sp_266_Normalized | precompiled | control | 5 | 4.6362 | 4.6268 | 0.0269 | 0.6% |
| B-sp_266_Normalized | precompiled | optimized | 5 | 4.5470 | 4.5361 | 0.0443 | 1.0% |
| M-eval-042 | compile_included | control | 5 | 5.8399 | 5.8647 | 0.0869 | 1.5% |
| M-eval-042 | compile_included | optimized | 5 | 5.5201 | 5.5521 | 0.0749 | 1.4% |
| M-eval-042 | precompiled | control | 5 | 3.6060 | 3.6234 | 0.0613 | 1.7% |
| M-eval-042 | precompiled | optimized | 5 | 3.2648 | 3.2221 | 0.0767 | 2.3% |
| M-eval-052 | compile_included | control | 5 | 14.5876 | 14.5564 | 0.1566 | 1.1% |
| M-eval-052 | compile_included | optimized | 5 | 14.2074 | 14.1865 | 0.0312 | 0.2% |
| M-eval-052 | precompiled | control | 5 | 5.1487 | 5.1469 | 0.0653 | 1.3% |
| M-eval-052 | precompiled | optimized | 5 | 4.6586 | 4.6589 | 0.0531 | 1.1% |
| M-eval-140 | compile_included | control | 5 | 11.4570 | 11.4572 | 0.2498 | 2.2% |
| M-eval-140 | compile_included | optimized | 5 | 11.1018 | 11.1889 | 0.1901 | 1.7% |
| M-eval-140 | precompiled | control | 5 | 9.4770 | 9.4437 | 0.1586 | 1.7% |
| M-eval-140 | precompiled | optimized | 5 | 9.1973 | 9.1689 | 0.2047 | 2.2% |
| M-eval-277 | compile_included | control | 5 | 5.4286 | 5.4627 | 0.1238 | 2.3% |
| M-eval-277 | compile_included | optimized | 5 | 5.3582 | 5.4189 | 0.1220 | 2.3% |
| M-eval-277 | precompiled | control | 5 | 2.5821 | 2.5565 | 0.0501 | 1.9% |
| M-eval-277 | precompiled | optimized | 5 | 2.5136 | 2.4856 | 0.0523 | 2.1% |
| M-eval-283 | compile_included | control | 5 | 5.0350 | 5.0646 | 0.1042 | 2.1% |
| M-eval-283 | compile_included | optimized | 5 | 4.9933 | 5.0285 | 0.0902 | 1.8% |
| M-eval-283 | precompiled | control | 5 | 2.4435 | 2.4266 | 0.0283 | 1.2% |
| M-eval-283 | precompiled | optimized | 5 | 2.3735 | 2.3604 | 0.0281 | 1.2% |

Median task-level precompiled speedup: 1.0293×; paired task bootstrap 95% interval: [1.0240146357485869, 1.114646393855224].
Performance gate for full rerun: False. Tasks requiring ten observations: [].

Both endpoints include final validation. Compile-included requests disable the compiler cache. Precompiled requests begin with a prepared schema and fresh document KV. Model load, unscored warm-ups, reference scoring and measurement-record serialization are outside the timer.

All observations are retained. Timing repetitions are not independent semantic trials. The subset was selected by admission and task-ID order, not observed speedup. Original 960-cell results are unchanged.
