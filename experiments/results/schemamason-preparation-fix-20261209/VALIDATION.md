# Preparation fix: GPU-host validation

Checkpoint: 2026-12-09T12:25:56-06:00. Full four-arm rerun active; this is a pilot/progress report, not final experiment results.

All limits and admission decisions remain in pinned-tokenizer TOKEN units. Hole cap 4096 including EOS; context headroom 8. Strict determinism, BF16, greedy seed 0 and reasoning off preserved.

| Task | Qwen8 preparation (s) | Qwen4 preparation (s) | Admission |
|---|---:|---:|---|
| M-eval-088 | 24.64 | 23.62 | context rejection |
| M-eval-086 | 22.93 | 22.39 | context rejection |
| M-eval-368 | 23.19 | 22.65 | context rejection |
| M-eval-364 | 31.58 | 32.07 | context rejection |
| M-eval-140 | 4.79 | 4.87 | admitted |

All five token context bounds exactly match the original checks. Four prior slow cases took 338–472 seconds in the stopped run; new hosts are not an identical-machine controlled repetition, so do not infer a precise causal speedup ratio. The recurrence equivalence tests establish unchanged capacity values independently of timing.

64 regressions passed. Smoke and pilot artifacts plus initial completed rows were SHA256 verified against remote copies. Initial 13 Qwen8 paired cells match status, output and exact prompt/output token IDs; this is subset evidence, not universal semantic equivalence.

No automatic guard or administrative deadline; user explicitly accepted continued billing. Per-cell generation limits unchanged. Monitor syncs/reports only; manual stop is required after completion. Current progress and errors: live-status.json and ../schemamason-runpod-status.md. Gates remain 3/7.
