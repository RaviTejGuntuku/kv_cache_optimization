# Prefetch Capacity MVP

- **Result ID:** `20260715_prefetch_capacity_mvp`
- **Date:** 2026-07-15
- **Hardware:** NVIDIA A100 80 GB PCIe
- **Implementations:** LMCache exact-prefix and LMCache CacheBlend
- **Workloads:** HBM pressure and HBM+DRAM pressure, each with steady and bursty arrivals
- **Scale:** 8 online runs, 64 requests per run, concurrency 8, mean 8 requests/s

## Result

All `512/512` requests have measured queue-entry and execution-start
timestamps. Median queue residence is approximately `10.6-11.0 ms` for steady
arrivals and `82-84 ms` for bursty arrivals.

The validated mixed-state H2D envelope moves one 32-block (`64 MiB`) request in
`3.630 ms` at `18.489 GB/s` (`8,816 blocks/s`). The workload exposes reusable
KV at `256 blocks/s`, or `2.90%` of that envelope. Every observed queue window
is therefore bandwidth-feasible for one serialized request-sized transfer
under the measured envelope.

Capacity is tighter than bandwidth. Eight active requests use 288 of 384 HBM
blocks, leaving room for only 96 prefetched blocks, or three 32-block request
objects. A burst exposes 256 reusable blocks, and the 512-block reusable
working set exceeds HBM by 128 blocks. Under this MVP load, admission,
eviction, and retention are the first constraints a perfect-information
prefetcher must handle.

## Artifacts

- `analysis/summary.json`: headline measurements
- `analysis/request_opportunity.jsonl`: per-request queue opportunity
- `analysis/queue_capacity_summary.csv`: run-level queue statistics
- `analysis/*.png`: queue, bandwidth, capacity, and TTFT relationships
- `ssd_proof/`: retained-cache run with 768 files totaling 1.611 GB
- per-run directories: summaries, manifests, request metrics, logs, and profiles

The canonical validated CUDA/NVTX/OSRT transfer trace is in
`../20260715_mvp_nsys_transfer/full`. The async vLLM profiles in this result
tree contain parent-process OSRT activity but no spawned EngineCore CUDA rows.
They must not be used to claim inference-integrated CUDA overlap. The SSD proof
demonstrates disk-tier residency, but this MVP did not directly measure SSD
read-to-DRAM service rate.
