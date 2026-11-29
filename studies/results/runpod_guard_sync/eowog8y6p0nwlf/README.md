# KV Cache Prefetching Research

This repository is now organized around the active prefetching and queue-visibility workstream.

The old Belady and eviction-policy work is preserved under [archive](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/archive) and is no longer part of the working set.

## Start Here

- [experiments/specs](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/specs): active experiment definitions
- [experiments/results](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results): active synced result bundles
- [pilots/results](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/pilots/results): pilot runs and sanity-check style bundles
- [docs](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/docs): active setup notes, planning docs, and paper materials
- [archive](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/archive): Belady-era experiments and legacy notes

## Repository Layout

```text
README.md
archive/
benchmarking/
datasets/
docs/
experiments/
  results/
  runs/
  specs/
pilots/
  results/
external/
generated/
scripts/
sglang/
```

What each directory is for:

- `experiments/specs/`: the active prefetching, headroom, and queue-visibility study definitions.
- `experiments/results/`: active result bundles. Folder names are prefixed with creation timestamps to make chronology obvious.
- `experiments/runs/`: reserved for new active raw runs. Legacy raw runs were moved to `archive/`.
- `pilots/results/`: pilots, smoke tests, and former sanity checks.
- `docs/`: human-written active documentation only.
- `archive/`: Belady, eviction, and other legacy experiment material that is not part of the current working set.
- `datasets/`: canonical workload data.
- `generated/`: rendered PDFs, exported figures, and scratch outputs.
- `benchmarking/`, `scripts/`, `external/`, `sglang/`: code and dependencies.

## Active Experiment Track

The current working set is:

- Oracle 0 headroom
- marginal counterfactuals
- missed-opportunity accounting
- constrained replay
- queue information visibility
- effective residency
- KV recovery crossover / recomputation

These all live under [experiments/specs](/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/specs).

## Notes

- There is no longer a second experiment root such as `studies/`.
- There is no duplicated `data/` alias. Use `datasets/`.
- There are no top-level result/spec symlink aliases. Use the real directories under `experiments/`.
