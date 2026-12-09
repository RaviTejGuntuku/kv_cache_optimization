# sharegpt_prefix_reordered_pilot_16x4 | vllm_apc

Token counts are the measured plot-source token counts for this run. The plotted rows are the first request from each prefix group; the same prefix object is reused by the later requests in that group in the full 64-request workload.

- Graph: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20260701-150929__oracle0_headroom_remote_sync/oracle0_headroom_hbm030_conc4_20260701T200714Z/prefix_sharegpt_vllm_apc/analysis/plots/prefill_oracle0_vs_baseline_by_request.png`
- Plot source CSV: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20260701-150929__oracle0_headroom_remote_sync/oracle0_headroom_hbm030_conc4_20260701T200714Z/prefix_sharegpt_vllm_apc/analysis/plots/oracle0_vs_baseline_per_request.csv`
- Companion CSV: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20260701-150929__oracle0_headroom_remote_sync/oracle0_headroom_hbm030_conc4_20260701T200714Z/prefix_sharegpt_vllm_apc/analysis/plots/oracle0_vs_baseline_request_table.csv`

| graph_label | request_id | prompt_tokens | reusable_tokens | reusable_pct | reuse_status | baseline_prefill_ms | oracle0_prefill_ms | prefill_saved_ms | prefill_saved_pct | baseline_cached_tokens | oracle0_cached_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g00r00 | group_00__req_00 | 11719 | 11719 | 100.0 | first touch in plotted order; 1/1 objects reused later in workload | 293.9 | 23.4 | 270.5 | 92.0 | 0 | 11712 |
| g03r00 | group_03__req_00 | 3848 | 3846 | 99.9 | first touch in plotted order; 1/1 objects reused later in workload | 293.9 | 23.4 | 270.5 | 92.0 | 0 | 3840 |
| g04r00 | group_04__req_00 | 4084 | 4084 | 100.0 | first touch in plotted order; 1/1 objects reused later in workload | 293.9 | 23.4 | 270.5 | 92.0 | 0 | 4080 |
| g08r00 | group_08__req_00 | 3150 | 3127 | 99.3 | first touch in plotted order; 1/1 objects reused later in workload | 293.9 | 23.4 | 270.5 | 92.0 | 0 | 3120 |
| g02r00 | group_02__req_00 | 3121 | 3120 | 100.0 | first touch in plotted order; 1/1 objects reused later in workload | 201.7 | 19.3 | 182.4 | 90.4 | 0 | 3120 |
| g06r00 | group_06__req_00 | 3278 | 3275 | 99.9 | first touch in plotted order; 1/1 objects reused later in workload | 201.7 | 19.3 | 182.4 | 90.4 | 0 | 3264 |
| g10r00 | group_10__req_00 | 2903 | 2891 | 99.6 | first touch in plotted order; 1/1 objects reused later in workload | 201.7 | 19.3 | 182.4 | 90.4 | 0 | 2880 |
| g01r00 | group_01__req_00 | 3617 | 2972 | 82.2 | first touch in plotted order; 1/1 objects reused later in workload | 201.7 | 19.3 | 182.4 | 90.4 | 0 | 2960 |
| g09r00 | group_09__req_00 | 2770 | 2770 | 100.0 | first touch in plotted order; 1/1 objects reused later in workload | 190.5 | 12.8 | 177.7 | 93.3 | 0 | 2768 |
| g16r00 | group_16__req_00 | 3529 | 3526 | 99.9 | first touch in plotted order; 1/1 objects reused later in workload | 190.5 | 12.8 | 177.7 | 93.3 | 0 | 3520 |
| g11r00 | group_11__req_00 | 3084 | 3071 | 99.6 | first touch in plotted order; 1/1 objects reused later in workload | 190.5 | 12.8 | 177.7 | 93.3 | 0 | 3056 |
| g18r00 | group_18__req_00 | 2726 | 2726 | 100.0 | first touch in plotted order; 1/1 objects reused later in workload | 190.5 | 12.8 | 177.7 | 93.3 | 0 | 2720 |
| g17r00 | group_17__req_00 | 2877 | 2877 | 100.0 | first touch in plotted order; 1/1 objects reused later in workload | 167.2 | 10.9 | 156.3 | 93.5 | 0 | 2864 |
| g20r00 | group_20__req_00 | 2771 | 2771 | 100.0 | first touch in plotted order; 1/1 objects reused later in workload | 167.2 | 10.9 | 156.3 | 93.5 | 0 | 2768 |
| g15r00 | group_15__req_00 | 3045 | 3043 | 99.9 | first touch in plotted order; 1/1 objects reused later in workload | 167.2 | 10.9 | 156.3 | 93.5 | 0 | 3040 |
| g13r00 | group_13__req_00 | 2518 | 2514 | 99.8 | first touch in plotted order; 1/1 objects reused later in workload | 167.2 | 10.9 | 156.3 | 93.5 | 0 | 2512 |

## Reusable Objects

The CSV includes the full `reusable_objects` list for each request. The Markdown table keeps the object list out of the main view so it remains readable beside the graph.
