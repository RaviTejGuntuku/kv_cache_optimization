# JIT KV Prefetcher Design

## Status

This document records the current design decisions and initial implementation
boundary for a just-in-time (JIT) host-to-HBM KV prefetcher. It does not claim
experimental results.

The initial scope is:

- prefill;
- exact-prefix KV reuse;
- fixed-size 16-token KV blocks;
- KV already available in host DRAM;
- fixed request scheduling order; and
- partial preload at KV-block granularity, with multiple blocks coalesced into
  each physical transfer.

SSD-to-host prefetching, request reordering, and approximate/non-prefix reuse
are outside the first implementation.

### Current implementation boundary

The first executable version uses one shared prefix tree and therefore makes
reuse decisions for complete logical KV blocks across all layers. Transfers
remain layerwise inside HiCache, but a block is published only after its full
all-layer transfer completes. A request that reaches admission first recomputes
the block without waiting; the in-flight transfer becomes an orphan and cannot
overwrite the recomputed KV.

True layer-granular reuse requires a separate prefix tree, readiness frontier,
and device-index mapping for every layer. That is the intended next
architecture, not behavior simulated inside the shared tree.

## Goals

The JIT prefetcher should:

1. reduce per-request prefill serving time;
2. increase effective logical prefill tokens served per second;
3. reuse every KV block that reaches HBM in time;
4. recompute blocks that cannot be delivered in time rather than waiting
   indefinitely; and
5. never evict KV belonging to an active request.

These are two performance objectives, latency and throughput, rather than one
weighted scalar. The evaluation will report both.

## Non-negotiable invariants

1. **Active KV is pinned.** A tree node with an active request reference is not
   an eviction candidate.
2. **Inactive KV is evictable.** Inactive tree nodes may be evicted to create
   room for a more urgent preload.
3. **No partial publication.** A block-layer slice is not visible as HBM-ready
   until its transfer completion event has fired.
4. **Partial preload is valid.** A request may reuse the blocks that arrived in
   time and recompute the remainder.
5. **No forced wait for a failed JIT plan.** If a needed block is not ready,
   the runtime falls back to recomputation. A transfer already submitted to
   CUDA may finish as an orphan, but its incomplete data is never consumed.
6. **Early is better than late.** The controller remains work-conserving when
   useful work and safe capacity are available. Slack is an urgency signal,
   not an objective that deliberately delays transfers toward zero.

## Terminology

This design uses two different buffers. They must not be conflated.

### Pending-block accumulator

A CPU-side software queue containing block-layer transfer descriptors that
have not yet been issued. It exists to combine small requests into efficient
physical transfers.

### HBM prefetch reserve

A dedicated quota of HBM KV pages that ordinary inactive cache residency
cannot consume. It provides destination capacity for JIT transfers even when
the ordinary HBM cache is full of non-active nodes.

The reserve is a quota within the normal addressable KV-page pool, not a
separate tensor requiring a second device-to-device copy. Prefetched pages can
therefore be used directly by attention after they become ready.

### Batch-size symbols

- `B_fetch` is the maximum number of KV blocks coalesced into one physical
  per-layer prefetch operation.
- `B_req` is the number of inference requests in a compute batch.
- `P` is the capacity of the dedicated HBM prefetch reserve, measured in
  logical KV blocks across all model layers.

The separate names avoid overloading the repository's existing `B` request-
batch notation.

## Independent per-layer scheduling

HiCache transfers KV layer by layer, and computation consumes KV layer by
layer. The JIT controller therefore maintains an independent pending-block
accumulator and deadline calculation for each model layer.

It does **not** take the minimum slack across all model layers to schedule one
monolithic request transfer. A late layer does not retroactively make an
earlier layer late, and later-layer transfers may overlap earlier-layer
computation.

The atomic policy item is:

```text
(request, KV block, model layer)
```

For item `i = (r, b, l)`:

```text
D_hat[i] = predicted time request r begins computing layer l
C_hat[i] = predicted completion time of the physical H2D batch containing i
S_hat[i] = D_hat[i] - C_hat[i]
```

Interpretation:

- `S_hat > 0`: predicted early;
- `S_hat = 0`: predicted exactly on time; and
- `S_hat < 0`: predicted late.

Queue position affects `D_hat`: it includes predicted remaining active work
and the predicted service time of request cohorts ahead of `r`. Transfer
pressure affects `C_hat`: it includes remaining in-flight H2D work, submission
overhead, batch size, and the profiled effective bandwidth under the current
GPU state.

The controller may subtract an empirically measured safety margin:

```text
S_safe[i] = S_hat[i] - prediction_margin
```

The margin is derived from recent over-prediction of slack; it is not an SLO.

When several items are placed in one physical layer batch, that batch uses the
earliest member deadline, equivalently the smallest member slack, for dispatch
priority. This minimum is across items sharing one physical operation, not
across model layers.

## Token batching for preloads

Each layer owns a pending-block accumulator. Candidate block-layer items are
ordered by safe slack. The controller issues one indexed H2D request containing
up to `B_fetch` KV blocks from that layer.

An accumulator is flushed when any of the following occurs:

1. **Size trigger:** it contains `B_fetch` eligible KV blocks.
2. **Time trigger:** the oldest eligible item has waited for the configured
   accumulation interval `Delta`.
3. **Urgency trigger:** waiting for the next size or time trigger would cause
   the earliest-deadline item to become late.
4. **Capacity trigger:** the available HBM destination capacity is smaller
   than `B_fetch`, but a smaller useful batch can be issued now.

Therefore, `B_fetch` is a maximum transfer batch size, not an all-or-nothing
requirement. Timer, urgency, and capacity flushes may issue fewer than
`B_fetch` blocks.

The first implementation uses one H2D stream and at most one issued JIT batch
at a time. Layer accumulators are logically independent, while physical batches
still serialize on that stream. After every completion, the controller
re-evaluates every layer's head candidate using current predictions.

The transfer path remains work-conserving: if the H2D stream is idle, HBM
capacity is available, and at least one candidate can still help a request, the
controller issues a batch rather than waiting merely to reduce positive slack.

## Candidate selection and partial preload

For exact-prefix reuse, the controller advances each request's usable prefix
frontier. It does not load disconnected later blocks while leaving an earlier
prefix gap unresolved.

For each layer and request, the controller exposes the next contiguous run of
host-resident, non-HBM blocks as candidates. It may admit only part of that run.

At a dispatch opportunity:

1. refresh predicted per-layer need times from the current request queue;
2. refresh predicted H2D time from the offline profile and online measurements;
3. remove candidates that have become active, ready, cancelled, or irrelevant;
4. sort eligible items by safe slack, using request order as a stable tie-break;
5. take up to `B_fetch` blocks for one layer, without crossing an unresolved
   prefix gap;
6. shrink the batch if the full batch would be late or would not fit; and
7. reserve HBM destinations and issue the indexed transfer.

If even one block cannot arrive in time, that item is left for recomputation
and the controller considers the next useful candidate.

## Dedicated HBM prefetch reserve

### Decision

The first implementation will use a dedicated HBM prefetch reserve.

Without a reserve, an HBM cache containing only active or otherwise
non-evictable pages can leave the prefetcher with no destination even when a
long queue provides ample transfer lead time. Reserving capacity makes this
failure mode explicit and gives the prefetcher a guaranteed opportunity that
ordinary inactive cache occupancy cannot consume.

### Semantics

- The reserve contains `P` KV blocks and uses the same physical KV layout as
  the normal HBM cache.
- General inactive cache allocation cannot consume unused reserve pages.
- JIT transfers allocate destination pages from the reserve first.
- Once a request becomes active, its prefetched pages become active and are
  pinned in place; no copy is performed.
- Active pages continue occupying physical HBM and cannot be reclaimed merely
  to restore the reserve.
- If the reserve is exhausted and no inactive HBM node is evictable, the new
  prefetch is deferred or rejected. The controller never evicts an active node.

The reserve guarantees that ordinary inactive caching cannot consume all JIT
destination capacity. It does not create memory when active requests themselves
occupy all HBM.

### Capacity tradeoff

Reserving `P` blocks reduces the HBM available to ordinary cache residency and
possibly to request concurrency. The reserve size is therefore an experimental
variable rather than an assumed free resource.

At minimum, evaluate:

```text
P = 0                          # shared-pool control
P = B_fetch                    # one transfer batch
P = 2 * B_fetch                # one batch ready and one batch filling
P = measured larger point      # only if the pilot shows continued benefit
```

Report prefill latency, effective prefill throughput, active concurrency,
cache eviction/refetch traffic, and reserve occupancy at every value of `P`.

## Eviction policy

When more HBM space is required, candidate victims are restricted to inactive
tree nodes.

Victims are ordered as follows:

1. inactive blocks with no known queued consumer;
2. otherwise, inactive blocks whose next predicted use is farthest in the
   future; and
3. on a tie, the least recently used inactive block.

The controller must not evict a nearer-use inactive block to admit a
farther-use block. A newly admitted preload must have an earlier predicted use
than the victim, unless the victim has no known future use.

Queued but unissued transfers are cancelled before evicting ready data.
In-flight transfers that cannot be cancelled are marked orphaned and their
destinations are reclaimed after completion.

## Runtime flow

```text
Request enters waiting queue
        |
        v
Predict request cohort and per-layer compute-start times
        |
        v
Create next contiguous block-layer candidates
        |
        v
Insert candidates into their per-layer accumulators
        |
        v
Flush on B blocks, Delta timeout, urgency, or capacity
        |
        v
Evict only eligible inactive nodes if destination space is needed
        |
        v
Reserve HBM pages and issue one batched indexed H2D operation
        |
        v
Publish each block-layer slice only after its completion event
        |
        v
At compute demand: reuse ready slices; recompute missing slices
        |
        v
Feed observed compute and transfer times back into the online profiler
```

The controller re-evaluates after request arrival, admission, completion,
transfer completion, eviction, material bandwidth change, or a material
prediction error.

## Profiling inputs

The profiler predicts durations, not absolute wall-clock deadlines. The queue
simulator accumulates predicted cohort durations to obtain request and
per-layer need times. Keeping these responsibilities separate makes prediction
error attributable to either service-time modeling or queue evolution.

### Offline compute profile

Measure per-layer and cohort service time as a function of:

- request size and shape;
- number of blocks that require computation;
- prefill batch size;
- total batch tokens; and
- concurrent decode or mixed-serving pressure.

The initial model is an interpretable robust regression rather than a black-box
online learner. For each layer, or for a validated group of layers with similar
timing, fit:

```text
layer_compute_ms =
    beta_0
    + beta_1 * logical_prompt_blocks
    + beta_2 * recomputed_blocks
    + beta_3 * B_req
    + beta_4 * total_batch_tokens
    + beta_5 * active_decode_requests
    + selected two-way interactions
```

Use Huber or ridge regression as the first implementation. Retain a measured
lookup-table/interpolation baseline and only add nonlinear terms when held-out
error demonstrates that they are necessary. Split train and validation data by
complete workload runs, not random rows from the same run.

The profile fitter consumes a CSV containing `kind=compute` and
`kind=transfer` rows. Compute rows contain `duration_ms`, `run_id`, and the
features above. Transfer rows contain `duration_ms`, `run_id`, and `bytes`.

```text
python -m benchmarking.jit_prefetch.fit_profile \
  --input PROFILE_ROWS.csv \
  --output JIT_PROFILE.json
```

Enable the experimental runtime with:

```text
SGLANG_JIT_PREFETCH_ENABLED=1
SGLANG_JIT_PREFETCH_PROFILE=JIT_PROFILE.json
SGLANG_JIT_PREFETCH_BATCH_BLOCKS=16
SGLANG_JIT_PREFETCH_FLUSH_INTERVAL_MS=1.0
SGLANG_JIT_PREFETCH_RESERVE_BLOCKS=16
```

### Offline transfer profile

For every layer-transfer path, measure:

- block count in `{1, 2, 4, 8, 16, 32, 64}`;
- bytes transferred;
- submission-to-start delay;
- DMA duration;
- effective bandwidth; and
- GPU state: idle, prefill, decode, or mixed.

Model submission delay separately from DMA service time:

```text
transfer_completion_ms = submission_delay_ms + dma_service_ms

dma_service_ms = alpha[layer, gpu_state]
                 + bytes / bandwidth[layer, gpu_state]
```

Use piecewise linear regression across block-count ranges if the measurements
show a batching knee. Read-buffer occupancy is always a capacity feature. Add
it to the duration regression only if held-out profiling shows that allocation
or fragmentation measurably changes completion time.

Choose `B_fetch` at the smallest batch size near the measured bandwidth
plateau, then validate timer-triggered smaller batches separately.

### Online correction

Update effective bandwidth, compute-time scaling, and prediction-error margins
from completed operations. Offline measurements initialize the model; live
measurements adapt it to current pressure.

The first implementation does not refit the offline regressions online. It
maintains a multiplicative EWMA correction for each prediction bucket, where a
bucket is identified by GPU state, layer or layer group, and transfer-size or
request-shape range:

```text
ratio_t = actual_duration_t / offline_prediction_t
scale_t = (1 - eta) * scale_(t-1) + eta * ratio_t
corrected_prediction_t = offline_prediction_t * scale_t
```

Keep bounded rolling residual windows for need-time and transfer-completion
predictions. The dangerous errors are a request becoming ready earlier than
predicted and a transfer completing later than predicted:

```text
early_need_error = max(0, predicted_need - actual_need)
late_transfer_error = max(0, actual_completion - predicted_completion)
```

Set the slack safety margin to a one-sided recent quantile of their sum:

```text
prediction_margin =
    quantile_q(early_need_error + late_transfer_error)
```

Use the corresponding held-out offline residual quantile during cold start.
Fall back to a global correction bucket until a more specific bucket has enough
samples. Log the EWMA scale, residual-window size, selected quantile, and margin
with every decision.

Recursive least squares or a nonlinear online model is deferred unless the
EWMA-corrected offline regression remains materially biased in the pilot.

## Slack measurements

For every block-layer item, persist both predicted and realized timing:

```text
predicted_need_ns
predicted_completion_ns
predicted_slack_ns
prediction_margin_ns
safe_slack_ns

actual_layer_compute_start_ns
actual_layer_transfer_complete_ns
actual_slack_ns
```

Realized slack is:

```text
S_actual[r,b,l] =
    actual_layer_compute_start[r,l]
    - actual_transfer_complete[r,b,l]
```

Also report:

```text
need_time_error       = actual_need - predicted_need
completion_time_error = actual_completion - predicted_completion
slack_error           = actual_slack - predicted_slack
transfer_lateness     = max(0, -actual_slack)
```

Negative transfer slack does not necessarily imply a request stall because the
runtime may recompute the missing block. Record actual wait time and recomputed
blocks separately.

## Required measurements

### Primary outcomes

- per-request admission-to-prefill-completion time;
- per-request queue-entry-to-prefill-completion time;
- effective logical prefill tokens per second;
- blocks actually reused;
- blocks recomputed; and
- gap to the existing HBM-ready oracle.

### Timing and batching

- predicted and realized slack per block-layer item;
- on-time block-layer fraction;
- block-layer lateness;
- accumulation wait time;
- flush reason: size, timer, urgency, or capacity;
- requested and completed blocks per physical batch;
- effective H2D bandwidth; and
- controller decision time.

### HBM reserve and eviction

- reserve occupancy in `RESERVED`, `IN_FLIGHT`, and `READY` states;
- reserve mean, time-weighted p95, and peak occupancy;
- time the reserve is full;
- prefetch deferrals caused by reserve exhaustion;
- inactive nodes evicted;
- active-node eviction attempts and successes, both required to be zero;
- evicted blocks later refetched;
- reload bytes and time; and
- request concurrency lost as `P` increases.

### Prediction accuracy

- signed and absolute need-time error;
- signed and absolute transfer-completion error;
- signed and absolute slack error;
- underprediction rate; and
- actual on-time percentage by predicted-slack bucket.

## Evaluation modes

Use one policy implementation with different information sources:

1. **ASAP baseline:** existing eager behavior.
2. **Clairvoyant JIT replay:** the JIT policy receives realized future compute
   and transfer timings from a recorded trace.
3. **Offline-profile JIT:** the policy uses only the static profile.
4. **Adaptive JIT:** the static profile is corrected by online measurements.

The existing HBM-ready condition remains the system upper bound. Clairvoyant
JIT is not labeled globally optimal; it isolates prediction error from policy
error.

## Initial implementation boundary

The first implementation includes:

- per-layer candidate accumulators;
- size-, timer-, urgency-, and capacity-triggered batch flushes;
- partial contiguous-prefix preload;
- one physical JIT H2D batch at a time;
- a dedicated HBM prefetch reserve;
- queue-aware inactive-node eviction;
- two-phase `LOADING -> READY` publication; and
- recomputation fallback.

It does not initially include multiple concurrent H2D streams, GPU request
reordering, SSD scheduling, or a global combinatorial optimizer.
