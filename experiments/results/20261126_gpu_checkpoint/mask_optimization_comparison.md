# Mask preparation optimization

Same replacement RTX 4090 host, serial cold requests, single greedy sample. Only mask-server binary changes. Not warm serving throughput.

All 15 optimized results validate; generated values and hole responses are unchanged from the original 15-task run.

| Task | Before total (s) | After total (s) | Before mask prep (s) | After mask prep (s) | Cold speedup |
|---|---:|---:|---:|---:|---:|
| D13 | 5.41 | 5.46 | 0.27 | 0.27 | 0.99× |
| benchmark-stress-35 | 173.33 | 26.00 | 152.75 | 5.31 | 6.67× |
| benchmark-stress-12 | 90.05 | 82.42 | 21.66 | 14.52 | 1.09× |

The compiler/runtime and model hashes/settings match across the paired runs. Task order differs: the before run measures these three cases; the after run follows the full 15-task manifest. This is a preliminary cold-cost comparison, not a repeated statistical latency study.

The runtime still prepares some domains lazily. Serving integration should prepare/cache them ahead of requests; prompt/context processing dominates several other cases.
