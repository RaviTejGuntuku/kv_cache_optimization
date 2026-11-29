# rag_main

- workload: `hotpotqa_rag_main_32req`
- system: `lmcache_cacheblend`
- requests measured: `32`
- object types in bundle: `approximate, nonprefix_exact, prefix_exact`
- object types observed in marginal outputs: `approximate, nonprefix_exact, prefix_exact`
- true missed rows: `95`
- positive marginal rows over true misses: `2`
- approximate rows: `16`
- repair-expected rows: `0`
- mean Oracle 0 gap (ms): `3.37`
- mean marginal gain over true misses (ms): `-17.653`

## True Misses by Object Type
- `approximate`: `16`
- `nonprefix_exact`: `79`

## Positive Marginal Rows by Object Type
- `nonprefix_exact`: `2`
