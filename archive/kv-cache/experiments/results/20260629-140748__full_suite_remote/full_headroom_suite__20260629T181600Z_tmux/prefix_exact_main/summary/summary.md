# prefix_exact_main

- workload: `shared_prefix_64x16`
- system: `vllm_apc`
- requests measured: `96`
- object types in bundle: `prefix_exact`
- object types observed in marginal outputs: `prefix_exact`
- true missed rows: `6`
- positive marginal rows over true misses: `6`
- approximate rows: `0`
- repair-expected rows: `0`
- mean Oracle 0 gap (ms): `2.346`
- mean marginal gain over true misses (ms): `34.879`

## True Misses by Object Type
- `prefix_exact`: `6`

## Positive Marginal Rows by Object Type
- `prefix_exact`: `6`
