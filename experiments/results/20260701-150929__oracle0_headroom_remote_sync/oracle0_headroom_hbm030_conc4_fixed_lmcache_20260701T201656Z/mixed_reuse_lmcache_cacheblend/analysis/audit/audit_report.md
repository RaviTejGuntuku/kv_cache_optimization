# Oracle 0 Measurement Audit: INVALID

- case_root: `studies/results/oracle0_headroom_remote_sync/oracle0_headroom_hbm030_conc4_fixed_lmcache_20260701T201656Z/mixed_reuse_lmcache_cacheblend`
- system: `lmcache_cacheblend`
- concurrency: `4`
- paired requests: `24`
- mean prefill gap ms: `-17.653837877636153`
- mean TTFT gap ms: `-16.241972257072728`

## Errors
- LMCache broad run has batch-shared timings under concurrency > 1; per-request Oracle gaps are not safe to interpret

## Warnings
- LMCache async-loading flag is missing on some rows; old runs need log/config confirmation
- 12 rows have prefill gaps below -5.0 ms
- 15 rows have TTFT gaps below -5.0 ms
