# mixed_reuse_aligned_pilot_24req | lmcache_cacheblend

Token counts are the measured plot-source token counts for this run. Each request has a shared prefix plus four reusable chunk objects; the nonreusable tail is not counted as reusable.

- Graph: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20260701-150929__oracle0_headroom_remote_sync/oracle0_broad_mixed_24req_20260701T212129Z/oracle0_fcfs_broad_headroom__mixed_reuse__lmcache_cacheblend__request_level/analysis/plots/prefill_oracle0_vs_baseline_by_request.png`
- Plot source CSV: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20260701-150929__oracle0_headroom_remote_sync/oracle0_broad_mixed_24req_20260701T212129Z/oracle0_fcfs_broad_headroom__mixed_reuse__lmcache_cacheblend__request_level/analysis/plots/oracle0_vs_baseline_per_request.csv`
- Companion CSV: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/20260701-150929__oracle0_headroom_remote_sync/oracle0_broad_mixed_24req_20260701T212129Z/oracle0_fcfs_broad_headroom__mixed_reuse__lmcache_cacheblend__request_level/analysis/plots/oracle0_vs_baseline_request_table.csv`

| graph_label | request_id | prompt_tokens | reusable_tokens | reusable_pct | reuse_status | baseline_prefill_ms | oracle0_prefill_ms | prefill_saved_ms | prefill_saved_pct | baseline_cached_tokens | oracle0_cached_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r0000 | broad_req_0000 | 2957 | 2610 | 88.3 | first touch in plotted order; 5/5 objects reused later in workload | 219.9 | 152.3 | 67.6 | 30.7 | 0 | 2294 |
| r0001 | broad_req_0001 | 2956 | 2609 | 88.3 | 1/5 objects reused from earlier plotted requests | 231.4 | 80.4 | 150.9 | 65.2 | 1309 | 2294 |
| r0002 | broad_req_0002 | 2956 | 2609 | 88.3 | 1/5 objects reused from earlier plotted requests | 133.8 | 83.2 | 50.6 | 37.8 | 1309 | 2294 |
| r0003 | broad_req_0003 | 2958 | 2610 | 88.2 | 3/5 objects reused from earlier plotted requests | 132.2 | 70.8 | 61.4 | 46.4 | 1966 | 1966 |
| r0004 | broad_req_0004 | 2957 | 2609 | 88.2 | 3/5 objects reused from earlier plotted requests | 125.8 | 58.3 | 67.4 | 53.6 | 1965 | 1965 |
| r0005 | broad_req_0005 | 2957 | 2609 | 88.2 | 3/5 objects reused from earlier plotted requests | 124.1 | 69.5 | 54.6 | 44.0 | 1964 | 1964 |
| r0006 | broad_req_0006 | 2958 | 2610 | 88.2 | 4/5 objects reused from earlier plotted requests | 130.6 | 67.4 | 63.2 | 48.4 | 2293 | 2293 |
| r0007 | broad_req_0007 | 2957 | 2609 | 88.2 | 4/5 objects reused from earlier plotted requests | 124.8 | 65.2 | 59.7 | 47.8 | 2295 | 2295 |
| r0008 | broad_req_0008 | 2957 | 2609 | 88.2 | 4/5 objects reused from earlier plotted requests | 120.3 | 46.9 | 73.4 | 61.0 | 2295 | 2295 |
| r0009 | broad_req_0009 | 2958 | 2610 | 88.2 | 4/5 objects reused from earlier plotted requests | 119.0 | 58.8 | 60.2 | 50.6 | 2294 | 2294 |
| r0010 | broad_req_0010 | 2957 | 2609 | 88.2 | 4/5 objects reused from earlier plotted requests | 117.2 | 46.7 | 70.5 | 60.1 | 2291 | 2291 |
| r0011 | broad_req_0011 | 2957 | 2609 | 88.2 | 4/5 objects reused from earlier plotted requests | 116.3 | 45.3 | 71.0 | 61.0 | 2292 | 2292 |
| r0012 | broad_req_0012 | 2957 | 2610 | 88.3 | 5/5 objects reused from earlier plotted requests | 129.0 | 57.0 | 72.0 | 55.8 | 2622 | 2622 |
| r0013 | broad_req_0013 | 2956 | 2609 | 88.3 | 5/5 objects reused from earlier plotted requests | 110.1 | 48.5 | 61.6 | 55.9 | 2621 | 2621 |
| r0014 | broad_req_0014 | 2955 | 2609 | 88.3 | 5/5 objects reused from earlier plotted requests | 104.6 | 53.3 | 51.3 | 49.0 | 2621 | 2621 |
| r0015 | broad_req_0015 | 2955 | 2610 | 88.3 | 5/5 objects reused from earlier plotted requests | 113.8 | 48.2 | 65.6 | 57.6 | 2622 | 2622 |
| r0016 | broad_req_0016 | 2954 | 2609 | 88.3 | 5/5 objects reused from earlier plotted requests | 114.0 | 53.1 | 60.9 | 53.4 | 2621 | 2621 |
| r0017 | broad_req_0017 | 2954 | 2609 | 88.3 | 5/5 objects reused from earlier plotted requests | 113.1 | 38.5 | 74.6 | 66.0 | 2621 | 2621 |
| r0018 | broad_req_0018 | 2957 | 2610 | 88.3 | 5/5 objects reused from earlier plotted requests | 110.1 | 41.4 | 68.8 | 62.4 | 2622 | 2622 |
| r0019 | broad_req_0019 | 2956 | 2609 | 88.3 | 5/5 objects reused from earlier plotted requests | 111.0 | 46.5 | 64.5 | 58.1 | 2621 | 2621 |
| r0020 | broad_req_0020 | 2956 | 2609 | 88.3 | 5/5 objects reused from earlier plotted requests | 107.5 | 44.3 | 63.2 | 58.8 | 2955 | 2955 |
| r0021 | broad_req_0021 | 2957 | 2610 | 88.3 | 5/5 objects reused from earlier plotted requests | 101.1 | 46.7 | 54.4 | 53.8 | 2956 | 2956 |
| r0022 | broad_req_0022 | 2956 | 2609 | 88.3 | 5/5 objects reused from earlier plotted requests | 100.9 | 34.6 | 66.4 | 65.7 | 2955 | 2955 |
| r0023 | broad_req_0023 | 2957 | 2609 | 88.2 | 5/5 objects reused from earlier plotted requests | 95.1 | 44.8 | 50.3 | 52.9 | 2956 | 2956 |

## Reusable Objects

The CSV includes the full `reusable_objects` list for each request. The Markdown table keeps the object list out of the main view so it remains readable beside the graph.
