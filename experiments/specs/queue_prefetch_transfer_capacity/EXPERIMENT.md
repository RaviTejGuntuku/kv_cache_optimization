# Queue-Visible Prefetch Transfer-Capacity Study

- **Experiment ID:** `queue-prefetch-transfer-capacity-v1-20260715`
- **Spec version:** `v4-mvp-complete`
- **MVP result IDs:** `20260715_mvp_nsys_transfer`, `20260715_prefetch_capacity_mvp`
- **Status:** minimum viable queue-opportunity and H2D-envelope study complete

## Objective

This study asks two descriptive questions:

1. When a request enters the FCFS queue, how much of its future reusable-KV
   demand is already visible?
2. Given the observed queue-residence window and measured tier service rates,
   how many 16-token KV blocks could HBM, DRAM, and SSD supply?

This is a resource-characterization study. It does not implement or compare a
prefetch policy, and it does not introduce another latency oracle.

## Fixed Unit and Implementations

Use one common block unit:

- `block_tokens = 16`
- one LMCache block is one vLLM cache block
- block bytes come from the runtime model shape and dtype

Profile the implementation paths separately:

- `lmcache_exact`: exact-prefix reuse
- `lmcache_cacheblend`: non-prefix and approximate reuse

The transfer-capacity result is physical rather than implementation-specific,
but implementation is retained because batching, staging, and synchronization
can change achieved bandwidth.

## Minimum Viable Workload Suite

The runnable MVP suite is indexed at:

- `generated/workload_lab/prefetch_capacity_suite_v1.json`

It is reproducible with:

```bash
python3 benchmarking/workload_generators/create_prefetch_capacity_workloads.py
```

### Inference-Integrated Bandwidth Demand

Path:

- `generated/workload_lab/prefetch_bandwidth_demand_ladder_v1`

This workload contains a preload/target pair for each reusable demand in
`{1, 2, 4, 8, 16, 32, 64}` blocks and repeats every size three times. At
`2 MiB/block`, target transfer demand ranges from `2 MiB` to `128 MiB`.

This complements, rather than replaces, the completed transfer
microbenchmark. The microbenchmark establishes the physical copy envelope;
this workload tests how much of that envelope survives inside LMCache exact or
LMCache+CacheBlend inference. The requested source tier is not guaranteed by
the JSONL: the runner must establish DRAM or SSD residency and Nsight must
verify the actual source path.

### Online Queue Opportunity

Four 64-request workloads keep prompt content, request order, reuse, mean
arrival rate (`8 requests/s`), and concurrency (`8`) fixed:

- `prefetch_queue_hbm_pressure_steady_v1`
- `prefetch_queue_hbm_pressure_bursty_v1`
- `prefetch_queue_hbm_dram_pressure_steady_v1`
- `prefetch_queue_hbm_dram_pressure_bursty_v1`

Steady arrivals are spaced `125 ms` apart. Bursty arrivals submit eight
requests together once per second. The effective HBM budget is `384` blocks.
The HBM-pressure pair has a `3,072`-block DRAM budget; the HBM+DRAM-pressure
pair has a `384`-block DRAM staging budget. All four variants have identical
request content and block accesses.

Each trace alternates two waves of eight reusable objects. There are 16
objects, each with 32 reusable blocks, for a 512-block reusable working set.
Each request also has four unique blocks. Thus an active eight-request wave
occupies 288 blocks, which fits the 384-block HBM budget, while the reusable
working set exceeds HBM by 128 blocks. Reuse recurs every 16 requests. The
HBM+DRAM variant uses a retained LMCache disk tier to exercise eviction beyond
the DRAM staging budget.

These timestamps define client submission times. The online runner must honor
them and export actual queue-entry and execution-start timestamps; fabricated
arrival times are not a substitute for measured queue residence.

## Original Full-Scale Fabricated Workloads

The workload-fabricator also produced two longer traces with identical request contents,
request order, arrivals, and reuse. Only declared tier capacity differs.

The tier capacities below are effective KV-cache budgets used to construct and
validate pressure. They are not claims that the RunPod machine physically has
only 1 GiB of HBM or 0.25 GiB of DRAM. A live runner must map these effective
budgets to the serving stack's cache-capacity controls while leaving enough HBM
for model weights and active-request KV.

### HBM Pressure

Path:

- `generated/workload_lab/queue_prefetch_hbm_pressure_v1`

Configuration:

- model: `mistralai/Mistral-7B-Instruct-v0.2`
- requests: `256`
- arrival rate: `8 requests/s`
- declared concurrency: `8`
- block size: `16 tokens`, `2 MiB` for this model/dtype
- accesses: `34,816`
- unique blocks: `3,072`
- reuse accesses: `31,744`
- effective tier capacities: HBM `384` blocks, DRAM `3,072` blocks,
  SSD `12,288` blocks

LRU validation:

- HBM reuse hits: `0`
- DRAM reuse hits: `31,744`
- SSD reuse hits: `0`

This trace produces HBM pressure while DRAM can retain the full accessed
working set.

### HBM and DRAM Pressure

Path:

- `generated/workload_lab/queue_prefetch_hbm_dram_pressure_v1`

The access trace is identical to the HBM-pressure trace. Effective capacities
are HBM `384` blocks, DRAM `96` blocks, and SSD `12,288` blocks.

LRU validation:

- HBM reuse hits: `0`
- DRAM reuse hits: `0`
- SSD reuse hits: `31,744`

OPT validation still exercises all tiers:

- HBM reuse hits: `11,904`
- DRAM reuse hits: `2,976`
- SSD reuse hits: `16,864`

This trace forces reusable blocks beyond both HBM and DRAM.

## Phase 1: Queue-Demand Trace

At request queue entry, record:

- `request_id`
- `queue_entry_ns`
- `queue_depth`
- `active_request_count`
- required reusable block ids
- each block's current tier
- reusable blocks and bytes in HBM, DRAM, and SSD

At request execution start, record:

- `execution_start_ns`
- `queue_residence_ms`
- blocks that changed tier during queue residence
- blocks and bytes made HBM-ready during queue residence
- blocks still outstanding by source tier

Derived demand rates:

- `visible_block_arrival_rate = newly_visible_nonresident_blocks / second`
- `visible_byte_arrival_rate = newly_visible_nonresident_bytes / second`
- `on_time_block_rate = blocks_HBM_ready_by_execution_start / second`
- `queue_window_coverage = blocks_HBM_ready_by_execution_start / visible_nonresident_blocks`

## Phase 2: Tier Transfer Envelope

Keep block size fixed and vary only transfer batch size:

- `blocks_per_batch in {1, 2, 4, 8, 16, 32, 64}`

Measure:

- DRAM to HBM
- SSD to host to HBM

Under GPU states:

- idle
- prefill
- decode
- mixed serving

Use three repetitions after warmup for the MVP. Record actual bytes rather than
inferring them only from requested block count.

The MVP GPU states are controlled synthetic proxies for idle, prefill-like
matrix multiplication, decode-like vector work, and mixed work. They
characterize the PCIe/copy envelope but are not substitutes for an Nsight trace
of the full inference runtime.

Metrics:

- completed blocks per second
- effective GB/s by stage and end-to-end
- transfer count and size distribution
- CUDA submission-to-start delay
- copy-engine active fraction
- copy/copy and copy/kernel overlap
- synchronization time
- prefill-kernel slowdown while copies are active
- CPU file-I/O, polling, lock, and scheduling waits

## Phase 3: Arrival-Rate Sweep

Replay each workload at:

- `arrival_rate_rps in {1, 2, 4, 8, 12, 16}`
- `concurrency in {1, 4, 8}`

Keep the request order fixed. Run both evenly spaced arrivals and one bursty
arrival schedule with the same mean rate.

The main load variable is:

```text
visible_KV_pressure =
    visible_nonresident_bytes_per_second
    / measured_sustainable_tier_to_HBM_bytes_per_second
```

Queue residence is an observed opportunity window, not a timing intervention.

## Nsight Systems Collection

Collect:

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --gpu-metrics-device=all \
  --cuda-memory-usage=true \
  --osrt-file-access=true \
  --force-overwrite=true \
  -o <output> \
  python <runner>
```

If GPU metrics are unavailable because of permissions, virtualization, or MIG,
retain CUDA/NVTX/OSRT tracing and record the limitation.

Add NVTX ranges per transfer batch:

- `queue_wait:<request_id>`
- `tier_read:<request_id>:<tier>:<block_count>`
- `h2d:<request_id>:<tier>:<block_count>`
- `request_active:<request_id>`

Use a sidecar event table for full block-id lists; do not place all block ids in
NVTX strings.

## Required Relationships and Plots

### Queue Information

- queue depth versus visible nonresident blocks
- queue residence time versus blocks made HBM-ready
- queue residence time versus transfer-envelope block capacity
- request arrival rate versus visible block-arrival rate

### Tier Capacity

- blocks per batch versus completed blocks per second, by tier and GPU state
- blocks per batch versus effective GB/s, by tier and GPU state
- concurrent copies versus aggregate blocks per second
- visible KV pressure versus queue-window coverage

### Timeline

For representative runs, use aligned time lanes for:

- request arrivals and queue depth
- outstanding visible blocks by source tier
- SSD reads
- H2D copies
- copy-engine activity
- prefill/decode kernels
- HBM-ready blocks

### Outcome Decomposition

For every arrival-rate and concurrency point, partition visible blocks into:

- already resident in HBM
- moved from DRAM during queue residence
- moved from SSD during queue residence
- still outstanding at execution start
- blocked by insufficient HBM room

## Required Outputs

- `queue_events.jsonl`
- `block_tier_events.jsonl`
- `transfer_batches.jsonl`
- `tier_transfer_envelope.csv`
- `arrival_rate_summary.csv`
- `nsys/`
- `plots/`
- `summary.json`

## Full-Study Completion Criteria

The study is complete when it can report, for each workload, arrival rate,
concurrency, and source tier:

- visible nonresident blocks per second
- achieved tier-to-HBM blocks per second
- measured sustainable tier-to-HBM blocks per second
- median and p90 queue-residence window
- median and p90 blocks serviceable within that window
- fraction of visible blocks HBM-ready by execution start
- whether bandwidth, queue opportunity, CPU/runtime delay, or HBM room was the
  first observed bottleneck

## MVP Results: 2026-07-15

Hardware and collection:

- NVIDIA A100 80 GB PCIe
- Nsight Systems 2024.6.2
- 84 validated H2D copies: 7 batch sizes x 4 GPU-state proxies x 3 repetitions
- all copies passed byte-for-byte integrity validation

Observed transfer envelope:

- median H2D bandwidth rises with batching and plateaus near `22-23 GB/s` at
  32-64 blocks for idle, prefill-like, and decode-like states
- mixed work reaches roughly `19-20 GB/s` at 32-64 blocks
- min/max ranges expose rare large submission/scheduling stalls; medians are
  therefore the primary capacity statistic

Artifacts:

- `experiments/results/20260715_mvp_nsys_transfer/full/profile.nsys-rep`
- `experiments/results/20260715_mvp_nsys_transfer/full/profile.sqlite`
- `experiments/results/20260715_mvp_nsys_transfer/full/raw/transfer_sweep.jsonl`
- `experiments/results/20260715_mvp_nsys_transfer/full/plots/`

Online queue pass:

- eight 64-request online runs completed: exact-prefix and CacheBlend across
  HBM/HBM+DRAM pressure and steady/bursty arrivals
- all `512/512` requests contain runtime queue-entry and execution-start
  timestamps
- steady median queue residence is approximately `10.6-11.0 ms`; bursty
  median queue residence is approximately `82-84 ms`
- a mixed-state 32-block (`64 MiB`) H2D copy takes `3.630 ms` at
  `18.489 GB/s`, or `8,816 blocks/s`
- offered reusable demand is `256 blocks/s` (`0.537 GB/s`), only `2.90%` of
  the measured mixed-state H2D envelope
- all 512 observed queue windows are long enough for one serialized 32-block
  H2D transfer under that envelope
- immediate HBM room is only 96 blocks, or three 32-block request objects,
  while one eight-request burst exposes 256 reusable blocks

The MVP therefore finds HBM admission/eviction/retention pressure before H2D
bandwidth pressure at this offered load. This is a feasibility statement under
perfect block knowledge, not a measured prefetch-policy speedup.

Online artifacts:

- `experiments/results/20260715_prefetch_capacity_mvp/README.md`
- `experiments/results/20260715_prefetch_capacity_mvp/analysis/summary.json`
- `experiments/results/20260715_prefetch_capacity_mvp/analysis/request_opportunity.jsonl`

Profiler boundary:

- use `20260715_mvp_nsys_transfer/full` for validated CUDA/NVTX/OSRT transfer
  metrics
- the async vLLM profiles in `20260715_prefetch_capacity_mvp` contain parent
  OSRT activity but no spawned EngineCore CUDA rows, so they are not evidence
  of inference-integrated CUDA overlap
- retained-cache validation created 768 SSD files totaling `1.611 GB`, which
  proves disk-tier residency; SSD-read-to-DRAM service rate was not directly
  measured and must not be inferred from the H2D envelope

The broader arrival-rate/concurrency sweep and direct SSD-read envelope remain
future work. They are outside this minimum viable run.

## Original Full-Study Time Estimate

On one A100/H100 80 GB GPU, after instrumentation exists:

- tier-transfer envelope pilot: `2-4 GPU hours`
- full batch-size/tier/GPU-state envelope with repetitions: `4-8 GPU hours`
- arrival-rate and concurrency sweep for both workloads: `6-12 GPU hours`
- Nsight export, joins, and plots: `0.5-1 engineering day`

Run the HBM-pressure workload first. Proceed to the HBM+DRAM-pressure workload
only after DRAM transfers are correctly attributed and block-byte accounting
matches the CUDA trace.

## Non-Goals

This study does not:

- choose a prefetch policy
- sweep block size
- search for an optimal earliness/lateness tolerance
- claim that unused copy-engine time is automatically safe to consume
- replace live validation with an unconstrained Oracle 0 result
