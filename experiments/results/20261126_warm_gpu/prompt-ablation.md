# Hole-prompt ablation

**COMPLETE**: 135/135 expected task/repetition measurements observed.

Every success is independently schema-validated. Missing measurements remain unmeasured. Warm medians require all expected warm repetitions to be present and valid; otherwise they are withheld. Fixed greedy repetitions measure latency variation, not independent semantic accuracy.

Changing prompt context can change choices, output length, and semantic quality. These are conformance/task-cost comparisons, not proven equivalent-work speedups. Changed outputs compare valid same-repetition pairs against full prompts.

- full: `full-8192.json` (SHA256 `d4e93895146e531de6f3e3225b200f13441e4d237e0191cd0c255432266b942f`)
- local: `local-8192.json` (SHA256 `0fbdf7ebb0687ac8250248f5c6d7c2c4039918944274ad9bfc5e0a94c278b078`)
- local-dedup: `local-dedup-full-8192.json` (SHA256 `3f6c3fa1e6a64b5068a61c4b84b6cf4117affc1675abc8f841424cbe2e44cae2`)

| Task | Prompt | Valid / expected | Invalid / failed / missing | Warm valid / expected | Warm median s | Input tokens | Generated tokens | Holes | Changed outputs / paired valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D13 | full | 3/3 | 0/0/0 | 2/2 | 1.736 | 9988.0 | 25.0 | 11.0 | — |
| D13 | local | 3/3 | 0/0/0 | 2/2 | 3.445 | 10528.0 | 52.0 | 18.0 | 3/3 |
| D13 | local-dedup | 3/3 | 0/0/0 | 2/2 | 4.572 | 10099.0 | 49.0 | 17.0 | 3/3 |
| benchmark-control-04 | full | 3/3 | 0/0/0 | 2/2 | 0.718 | 2851.0 | 14.0 | 7.0 | — |
| benchmark-control-04 | local | 3/3 | 0/0/0 | 2/2 | 2.006 | 3604.0 | 50.0 | 9.0 | 3/3 |
| benchmark-control-04 | local-dedup | 3/3 | 0/0/0 | 2/2 | 1.993 | 3604.0 | 50.0 | 9.0 | 3/3 |
| benchmark-stress-35 | full | 3/3 | 0/0/0 | 2/2 | 52.948 | 25451.0 | 1070.0 | 11.0 | — |
| benchmark-stress-35 | local | 0/3 | 0/3/0 | 0/2 | — | — | — | — | 0/0 |
| benchmark-stress-35 | local-dedup | 3/3 | 0/0/0 | 2/2 | 4.774 | 36801.0 | 29.0 | 9.0 | 3/3 |
| benchmark-control-13 | full | 3/3 | 0/0/0 | 2/2 | 1.552 | 3333.0 | 29.0 | 9.0 | — |
| benchmark-control-13 | local | 3/3 | 0/0/0 | 2/2 | 1.908 | 2628.0 | 34.0 | 10.0 | 3/3 |
| benchmark-control-13 | local-dedup | 3/3 | 0/0/0 | 2/2 | 1.926 | 2628.0 | 34.0 | 10.0 | 3/3 |
| benchmark-stress-12 | full | 3/3 | 0/0/0 | 2/2 | 59.153 | 394230.0 | 464.0 | 55.0 | — |
| benchmark-stress-12 | local | 3/3 | 0/0/0 | 2/2 | 62.015 | 328505.0 | 607.0 | 65.0 | 3/3 |
| benchmark-stress-12 | local-dedup | 3/3 | 0/0/0 | 2/2 | 41.730 | 260568.0 | 453.0 | 65.0 | 3/3 |
| benchmark-control-03 | full | 3/3 | 0/0/0 | 2/2 | 0.833 | 1137.0 | 14.0 | 4.0 | — |
| benchmark-control-03 | local | 3/3 | 0/0/0 | 2/2 | 1.130 | 1205.0 | 19.0 | 5.0 | 3/3 |
| benchmark-control-03 | local-dedup | 3/3 | 0/0/0 | 2/2 | 1.161 | 1205.0 | 19.0 | 5.0 | 3/3 |
| benchmark-control-09 | full | 3/3 | 0/0/0 | 2/2 | 2.040 | 9364.0 | 39.0 | 14.0 | — |
| benchmark-control-09 | local | 3/3 | 0/0/0 | 2/2 | 1.757 | 3600.0 | 32.0 | 10.0 | 3/3 |
| benchmark-control-09 | local-dedup | 3/3 | 0/0/0 | 2/2 | 1.804 | 3598.0 | 32.0 | 10.0 | 3/3 |
| benchmark-stress-26 | full | 3/3 | 0/0/0 | 2/2 | 2.763 | 11873.0 | 37.0 | 12.0 | — |
| benchmark-stress-26 | local | 3/3 | 0/0/0 | 2/2 | 4.757 | 8124.0 | 66.0 | 14.0 | 3/3 |
| benchmark-stress-26 | local-dedup | 3/3 | 0/0/0 | 2/2 | 2.701 | 7952.0 | 41.0 | 14.0 | 3/3 |
| T02 | full | 3/3 | 0/0/0 | 2/2 | 1.936 | 3457.0 | 50.0 | 8.0 | — |
| T02 | local | 3/3 | 0/0/0 | 2/2 | 2.383 | 3003.0 | 64.0 | 8.0 | 3/3 |
| T02 | local-dedup | 3/3 | 0/0/0 | 2/2 | 2.496 | 3003.0 | 64.0 | 8.0 | 3/3 |
| T05 | full | 3/3 | 0/0/0 | 2/2 | 1.228 | 6158.0 | 26.0 | 8.0 | — |
| T05 | local | 3/3 | 0/0/0 | 2/2 | 1.167 | 4654.0 | 26.0 | 8.0 | 0/3 |
| T05 | local-dedup | 3/3 | 0/0/0 | 2/2 | 1.182 | 4654.0 | 26.0 | 8.0 | 0/3 |
| T06 | full | 3/3 | 0/0/0 | 2/2 | 2.326 | 3430.0 | 34.0 | 5.0 | — |
| T06 | local | 3/3 | 0/0/0 | 2/2 | 2.494 | 2947.0 | 34.0 | 5.0 | 0/3 |
| T06 | local-dedup | 3/3 | 0/0/0 | 2/2 | 2.264 | 2947.0 | 34.0 | 5.0 | 0/3 |
| T08 | full | 3/3 | 0/0/0 | 2/2 | 10.331 | 24714.0 | 100.0 | 14.0 | — |
| T08 | local | 3/3 | 0/0/0 | 2/2 | 9.178 | 15776.0 | 86.0 | 13.0 | 3/3 |
| T08 | local-dedup | 3/3 | 0/0/0 | 2/2 | 9.173 | 15272.0 | 86.0 | 13.0 | 3/3 |
| T10 | full | 3/3 | 0/0/0 | 2/2 | 5.989 | 29562.0 | 95.0 | 19.0 | — |
| T10 | local | 3/3 | 0/0/0 | 2/2 | 5.420 | 23163.0 | 95.0 | 19.0 | 0/3 |
| T10 | local-dedup | 3/3 | 0/0/0 | 2/2 | 6.356 | 21234.0 | 95.0 | 19.0 | 0/3 |
| T11 | full | 3/3 | 0/0/0 | 2/2 | 5.030 | 30632.0 | 84.0 | 20.0 | — |
| T11 | local | 3/3 | 0/0/0 | 2/2 | 4.697 | 24405.0 | 84.0 | 20.0 | 3/3 |
| T11 | local-dedup | 3/3 | 0/0/0 | 2/2 | 4.203 | 19913.0 | 76.0 | 18.0 | 3/3 |
| T18 | full | 3/3 | 0/0/0 | 2/2 | 7.068 | 37072.0 | 103.0 | 22.0 | — |
| T18 | local | 3/3 | 0/0/0 | 2/2 | 4.663 | 21646.0 | 75.0 | 18.0 | 3/3 |
| T18 | local-dedup | 3/3 | 0/0/0 | 2/2 | 5.047 | 24031.0 | 84.0 | 21.0 | 3/3 |
