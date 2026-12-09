# Admission v4 GPU coverage validation

36/36 requests completed with schema-valid JSON: 18 Nemo tasks × two regimes, one observation per regime. No execution failure, timeout or context exhaustion. 76 files SHA256-verified on this Mac.

Every task returned identical output and prompt/output token IDs in both regimes. The six overlapping timing-study tasks also match the admission-v3 optimized control, including mask diagnostics. No fresh task-rubric scoring was performed. These are correctness/coverage observations, not stable latency estimates.

| Task | Compile included (s) | Precompiled (s) | Schema outcome |
|---|---:|---:|---|
| B-sp_266_Normalized | 11.9255 | 6.1094 | valid / valid |
| M-eval-042 | 9.5143 | 2.7777 | valid / valid |
| M-eval-052 | 31.5683 | 4.9621 | valid / valid |
| M-eval-140 | 17.5453 | 12.6634 | valid / valid |
| M-eval-272 | 15.3981 | 6.0094 | valid / valid |
| M-eval-277 | 10.8973 | 3.4100 | valid / valid |
| M-eval-283 | 10.3342 | 3.1574 | valid / valid |
| M-eval-284 | 11.7012 | 4.7907 | valid / valid |
| M-eval-290 | 13.4086 | 3.9955 | valid / valid |
| M-eval-293 | 11.9598 | 4.2583 | valid / valid |
| M-eval-418 | 15.4738 | 7.6123 | valid / valid |
| M-eval-434 | 8.0174 | 2.9260 | valid / valid |
| M-eval-462 | 10.9508 | 4.8699 | valid / valid |
| M-eval-467 | 9.8304 | 3.0319 | valid / valid |
| T12 | 16.0985 | 8.3939 | valid / valid |
| T14 | 9.5788 | 3.4974 | valid / valid |
| mdonigian-eval-063 | 11.7042 | 4.9108 | valid / valid |
| mdonigian-eval-342 | 26.9962 | 18.6736 | valid / valid |

Admission coverage on the original 60 tasks: Nemo18 admitted,41 context refusals,1 structural rejection. Other three model profiles0 admitted,59 context refusals,1 structural rejection each. Refusals remain visible and are not counted as successful generation.
