# Matched GPU performance pilot

160 measured requests; all valid: True; trajectory mismatches: 0.

| Task | Regime | Version | n | Mean (s) | Median (s) | Std dev (s) | CV |
|---|---|---|---:|---:|---:|---:|---:|
| B-sp_266_Normalized | compile_included | control | 10 | 10.1832 | 9.8907 | 1.0072 | 9.9% |
| B-sp_266_Normalized | compile_included | optimized | 10 | 11.7409 | 11.7467 | 0.5108 | 4.4% |
| B-sp_266_Normalized | precompiled | control | 10 | 7.2487 | 7.1202 | 0.5490 | 7.6% |
| B-sp_266_Normalized | precompiled | optimized | 10 | 6.6155 | 6.5694 | 0.3144 | 4.8% |
| M-eval-042 | compile_included | control | 5 | 9.3611 | 9.2447 | 0.7290 | 7.8% |
| M-eval-042 | compile_included | optimized | 5 | 9.4212 | 9.4147 | 0.3838 | 4.1% |
| M-eval-042 | precompiled | control | 5 | 5.4395 | 5.2878 | 0.2852 | 5.2% |
| M-eval-042 | precompiled | optimized | 5 | 2.9001 | 2.8552 | 0.1185 | 4.1% |
| M-eval-052 | compile_included | control | 10 | 30.6711 | 29.8600 | 3.1098 | 10.1% |
| M-eval-052 | compile_included | optimized | 10 | 30.4800 | 30.0459 | 2.1208 | 7.0% |
| M-eval-052 | precompiled | control | 10 | 7.6701 | 7.6070 | 0.3752 | 4.9% |
| M-eval-052 | precompiled | optimized | 10 | 5.0756 | 5.0634 | 0.1472 | 2.9% |
| M-eval-140 | compile_included | control | 5 | 18.9308 | 18.1074 | 1.5824 | 8.4% |
| M-eval-140 | compile_included | optimized | 5 | 18.0281 | 18.0266 | 0.6444 | 3.6% |
| M-eval-140 | precompiled | control | 5 | 15.2590 | 14.9906 | 1.2849 | 8.4% |
| M-eval-140 | precompiled | optimized | 5 | 12.6934 | 12.5697 | 0.4454 | 3.5% |
| M-eval-277 | compile_included | control | 5 | 8.9527 | 8.8062 | 0.4948 | 5.5% |
| M-eval-277 | compile_included | optimized | 5 | 10.7600 | 10.8129 | 0.4444 | 4.1% |
| M-eval-277 | precompiled | control | 5 | 4.0014 | 3.9245 | 0.2828 | 7.1% |
| M-eval-277 | precompiled | optimized | 5 | 3.3683 | 3.3627 | 0.1100 | 3.3% |
| M-eval-283 | compile_included | control | 5 | 8.4783 | 8.3233 | 0.6523 | 7.7% |
| M-eval-283 | compile_included | optimized | 5 | 10.2932 | 10.2646 | 0.2997 | 2.9% |
| M-eval-283 | precompiled | control | 5 | 3.8247 | 3.7285 | 0.2555 | 6.7% |
| M-eval-283 | precompiled | optimized | 5 | 3.2495 | 3.2734 | 0.0495 | 1.5% |

Median task-level precompiled speedup: 1.1798×; paired task bootstrap 95% interval: [1.1114378003528578, 1.6771782019087733].
Performance gate for full rerun: False. Tasks requiring ten observations: [].

Both endpoints include final validation. Compile-included requests disable the compiler cache. Precompiled requests begin with a prepared schema and fresh document KV. Model load, unscored warm-ups, reference scoring and measurement-record serialization are outside the timer.

All observations are retained. Timing repetitions are not independent semantic trials. The subset was selected by admission and task-ID order, not observed speedup. Original 960-cell results are unchanged.

## Interpretation and scope

Hardware: one Secure A40 at $0.59/hour; pinned Mistral Nemo. Control aedd5f73c versus optimized 5a16c13b9. Both use admission v3 and identical native code. Two runtime changes reuse prepared admission envelopes/hash prefixes and immutable vocabulary serialization. No prompt, token choice, mask or scoring change.

All 80 matched pairs have exactly equal outputs, prompt/output token IDs, mask diagnostics and semantic scores. The semantic_score fields are explicitly not_scored in this timing runner; their equality is not a rubric evaluation. Exact output equality establishes unchanged semantic behavior on this subset, not universal semantic accuracy. All 160 raw observations are retained and SHA256-verified locally.

Five repeats per task/arm/regime, extended to ten for the two tasks whose compilation-inclusive CV exceeded 10%. Unequal repetition counts make pooled means overweight those two tasks; the following means give each task equal weight.

| Regime | Control mean (s) | Optimized mean (s) | Reduction |
|---|---:|---:|---:|
| compile_included | 14.4295 | 15.1206 | -4.8% |
| precompiled | 7.2406 | 5.6504 | 22.0% |

Tasks still above 10% CV after ten: ['M-eval-052']. The primary bootstrap resamples only six tasks and is conditional on this selected subset. It is not a full-workload confidence interval.

Compilation-inclusive cost includes new vocabulary/context preparation. Precompiled runtime is the user-prioritized endpoint. Component timers in component-observations.csv overlap; they must not be added as disjoint percentages. Per-task mean, median and variability are above and in the figure.

Full 960-cell rerun remains blocked by conservative admission coverage. Original results and adjudications are unchanged. Separate admission-v4 GPU results are reported independently.

## Remaining work

1. Admission coverage: replace schema-wide maximum renderer terms with safe per-hole terms and audit tokenizer expansion bounds. Preserve every feasible branch and full configured hole budgets; a conservative refusal is not a proof that the request is impossible. Re-run envelope checks and the original failure cases for each bound change.
2. Runtime: GPU decode dominates most optimized tasks. Host mask handling remains substantial for B-sp_266_Normalized and M-eval-140. Investigate precompiled transition/mask tables and transport/state reuse; require exact allowed-token, prompt and output equality, and measure retained-memory tradeoffs. These are proposed follow-ups, not changes included in this study.
3. Termination evidence: expand generated schemas, multiple randomized selector seeds, and tokenizer edge cases. Current finite tests are evidence rather than proof of all accepted programs; infrastructure failures and wall-clock guarantees remain separate from finite token completion.

## Measured runtime components

Task-balanced precompiled means: admission 0.3809→0.0014s; mask setup 1.2575→0.2036s; host mask handling 1.3838→1.3675s; GPU decode 3.0627→2.9405s. These overlapping diagnostics support the intended removal of admission/setup work. The GPU model work and kernels were unchanged; small GPU timing differences are not evidence of a new inference optimization. See runtime-components.png for every task.

## Separate admission-v4 GPU check

36/36 requests across all 18 admitted Nemo tasks completed schema-valid. Regime outputs/tokens/masks matched for all 18; all 12 overlapping task/regime comparisons match admission-v3 optimized outputs/tokens/masks. See ADMISSION-COVERAGE.md. All 76 coverage files hash-verified locally. This is not a new semantic-rubric evaluation.

## Resource cleanup

Pod ubm0odyd1o6z88 confirmed EXITED after a verified source/results sync with zero remaining differences. Stop requested December 9 at 03:17:05 Central, before the 04:58 deadline. One A40 at $0.59/hour; approximately $0.78 compute plus storage. Guard remains enabled for the stopped pod and scheduled disk cleanup. See confirmed-stop.json.
