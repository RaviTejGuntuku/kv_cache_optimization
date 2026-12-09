# Oracle 0 Measurement Audit: INVALID

- case_root: `studies/results/oracle0_headroom_remote_sync/oracle0_headroom_hbm030_conc4_fixed_lmcache_20260701T201656Z/rag_lmcache_cacheblend`
- system: `lmcache_cacheblend`
- concurrency: `4`
- paired requests: `16`
- mean prefill gap ms: `1.1010287562385201`
- mean TTFT gap ms: `-19.668712513521314`

## Errors
- LMCache broad run has batch-shared timings under concurrency > 1; per-request Oracle gaps are not safe to interpret

## Warnings
- LMCache async-loading flag is missing on some rows; old runs need log/config confirmation
- 7 rows have prefill gaps below -5.0 ms
- 7 rows have TTFT gaps below -5.0 ms
