# Oracle 0 vs SOTA Percent Delta Summary

| Comparison | Requests | Mean prompt tok | Mean reusable tok | Baseline prefill ms | Oracle prefill ms | Saved prefill ms | Prefill reduction | Baseline TTFT ms | Oracle TTFT ms | Saved TTFT ms | TTFT reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM APC vs Oracle 0 | 16 | 3690.0 | 3645.8 | 213.33 | 16.63 | 196.70 | 92.3% | 315.91 | 39.68 | 276.22 | 86.6% |
| LMCache+CacheBlend vs Oracle 0 | 24 | 2956.5 | 2609.3 | 125.24 | 58.41 | 66.83 | 54.0% | 140.19 | 75.19 | 65.01 | 46.6% |

## LMCache Oracle Timing Boundary

| Metric | Mean ms |
|---|---:|
| Raw oracle prefill before exclusion | 139.36 |
| Excluded HBM materialization/fetch | 80.95 |
| Repair compute included in Oracle timing | 36.01 |
| Total observed LMCache load path | 119.07 |