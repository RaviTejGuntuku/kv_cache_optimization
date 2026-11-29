# mixed_reuse_main

- workload: `mixed_reuse_1024req`
- system: `lmcache_cacheblend`
- requests measured: `64`
- object types in bundle: `approximate, nonprefix_exact, prefix_exact`
- object types observed in marginal outputs: `approximate, nonprefix_exact, prefix_exact`
- true missed rows: `108`
- positive marginal rows over true misses: `108`
- approximate rows: `64`
- repair-expected rows: `64`
- mean Oracle 0 gap (ms): `3.731`
- mean marginal gain over true misses (ms): `60.183`

## True Misses by Object Type
- `nonprefix_exact`: `81`
- `prefix_exact`: `27`

## Positive Marginal Rows by Object Type
- `nonprefix_exact`: `81`
- `prefix_exact`: `27`
