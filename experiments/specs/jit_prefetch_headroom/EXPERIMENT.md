# Two-Hour JIT Prefetch Headroom Experiment

## Study at a glance

| Item | Choice |
|---|---|
| Status | Implemented and statically validated; Vista pilot not yet run |
| Question | How much of the stock HiCache-to-HBM-oracle prefill gap does the environment-aware JIT prefetcher close? |
| Scope | Prefill only; pinned CPU DRAM to GPU HBM; all-layer request scheduling |
| Model | `Qwen/Qwen2.5-7B-Instruct` |
| KV block | 16 tokens |
| Reuse fraction | 50%: `F=K` for every request |
| Systems | HBM oracle, stock instrumented HiCache, adaptive JIT HiCache |
| Batch sizes | `B={1,16,32}` |
| Workloads | Monotonic `K={16,256,Kmax(B)}` plus `Kmax,16,Kmax` transition stress |
| Repetitions | 1 untimed warm-up and 3 retained paired trials |
| Runtime | Target 2 hours wall time; hard measurement deadline at 100 minutes |
| Hardware | One Vista GH node, submitted manually by the user |

This is an illustrative policy comparison, not the final parameter sweep. It
keeps the small, middle, and pressure execution shapes while spending its
limited runtime on paired repetitions of the three systems.

## 1. Research question and hypotheses

The primary question is:

> For known future KV demand, can live deadline, queue, transfer-pressure, and
> HBM-capacity information reduce per-request prefill time and increase prefill
> throughput relative to stock HiCache?

The HBM oracle places every reusable KV block in its correct HBM slot before
timing begins. It still performs attention over the entire prompt and computes
the fresh suffix. It therefore measures the remaining headroom after timed H2D
movement is removed, not a no-compute baseline.

The hypotheses are:

1. JIT lowers admission-to-prefill-completion latency and raises fresh-token
   prefill throughput relative to stock HiCache.
2. The improvement is explained by more request-layer KV arriving on time and
   less critical-path KV stall, rather than by serving a different workload.
3. JIT approaches but does not outperform the paired HBM oracle beyond normal
   measurement noise.
4. JIT never evicts active KV, never waits for a late speculative transfer,
   and never corrupts a recomputed block with a late transfer completion.

## 2. Compared systems

Every retained point runs the same request objects, tokens, seeds, order, and
batch shape on exactly three systems:

1. **`hbm_oracle`**: all reusable KV is ready in HBM before timed admission.
2. **`instrumented_sglang_hicache`**: the current HiCache path with JIT disabled.
3. **`jit_sglang_hicache`**: the same HiCache runtime with adaptive JIT enabled,
   using the separately calibrated duration profile and live error correction.

LMCache is not part of this policy experiment. It appeared in the earlier
Headroom 2/3 study to compare cache systems; here stock HiCache is the control
for the new HiCache JIT policy.

The two HiCache variants receive the same host-cache budget. JIT's dedicated
HBM reserve is charged against its ordinary KV capacity, so it does not receive
additional HBM. No system may evict KV belonging to an active request.

## 3. Workload inherited from Headroom 2/3

All sizes are per request:

- `K`: reusable 16-token KV blocks fetched from pinned CPU DRAM;
- `F`: fresh 16-token blocks recomputed by normal prefill;
- `F=K`, giving 50% requested reuse; and
- `Kmax(B)`: the largest common safe point allowed by context length, exact
  cohort token cap, host-cache capacity, HBM capacity, and the pilot.

Each batch lane owns a distinct reusable prefix object and a distinct suffix.
Reusable page sets are pairwise disjoint within a batch. Reuse is longitudinal
only: no request may obtain an intra-batch cache hit from another lane.

### Monotonic workload

For `B={1,16,32}`, run:

```text
K = 16, 256, Kmax(B)
F = K
```

Deduplicate `Kmax(B)` if it equals an existing anchor. Run points from small to
large. The exact-cohort cap remains 131,072 logical prompt tokens.

### Transition workload

At `B=16`, run one short pressure transition per repetition:

```text
Kmax(16), 16, Kmax(16)
```

This isolates whether a large preload leaves queue, reserve, or eviction state
that harms a small request and its following large request. Restricting the
transition panel to `B=16` preserves this behavior check without displacing the
three retained repetitions in the main comparison.

## 4. Calibration and online correction

Calibration is a separate, bounded phase on the same Vista GPU. Calibration
rows are never reused as evaluation rows.

### Offline duration profile

Measure:

- per-layer compute duration over representative fresh-token counts and batch
  shapes `B={1,16,32}`; and
- H2D duration for coalesced transfer sizes `{1,4,8,16,32}` KV blocks under
  low and high transfer pressure.

Fit the existing regression profile used by the JIT runtime. Persist both the
raw calibration CSV and fitted JSON. Select `B_fetch` as the smallest transfer
batch reaching at least 90% of the measured bandwidth plateau. Set the initial
dedicated reserve to `P=2*B_fetch` blocks: one batch may be ready while another
is being filled. This is a fixed choice for the evaluation, not a tuned result.

### Online correction

During evaluation, retain the implemented one-sided safety correction from
recent compute- and transfer-duration residuals. Log the static prediction,
online correction, final prediction, and realized duration for every decision.
Reset online estimator state at each process boundary and use the same declared
warm-up protocol for every retained JIT point.

The first implementation uses one request-level need time for an all-layer KV
load. The trace still records layerwise transfer completion and compute start,
so realized layer slack can be measured independently. It coalesces up to
`B_fetch` KV blocks and flushes on batch size, timer, urgency, or capacity
pressure. Separate per-layer prefix trees and scheduling remain future work.

## 5. Primary outcomes

The experiment has two co-primary service outcomes:

1. **Per-request serving time:** scheduler admission to timing-enabled CUDA
   completion after prefill logits, reported as paired p50 and p90 latency.
2. **Prefill throughput:** backend-confirmed fresh computed tokens divided by
   cohort prefill time. Also report logical prompt tokens/s as a secondary
   effective-service rate.

For each non-oracle system, report the paired absolute and relative gap to the
HBM oracle. For JIT, additionally report the paired improvement over stock
HiCache. Three trials support an illustrative interval and variance estimate;
they are not enough for a definitive tail-latency claim.

## 6. Explanatory measurements

For every request-layer demand, define:

```text
actual_slack = block_need_time - required_KV_ready_time
```

Positive slack means the KV arrived early; zero is exactly on time; negative
slack means it arrived late. Record predicted slack using the same sign
convention. Report distributions rather than taking a minimum across layers.

Measure and persist:

- on-time request-layer fraction and late blocks at demand;
- critical-path KV stall in milliseconds and as a fraction of prefill time;
- signed and absolute slack-prediction error;
- H2D bytes, transfer duration, effective bandwidth, descriptor size, and
  queue depth;
- read-reserve occupancy in `RESERVED`, `IN_FLIGHT`, and `READY` states,
  including mean, time-weighted p95, peak, full time, and byte-time;
- capacity deferrals, inactive-node evictions, reloads, and orphaned late
  transfers;
- controller decision time and flush reason; and
- backend-confirmed cache hits, recomputed blocks, and output digest.

Persist `actual_slack_ns` with that convention and derive
`transfer_lateness_ns=max(0,-actual_slack_ns)` so plots cannot silently mix
arrival margin with lateness.

## 7. Hard correctness and no-harm invariants

A point is invalid if any of the following fails:

- exact token, request cohort, order, and cache-source match;
- semantic output equivalence across all three systems;
- complete timing-enabled `prefill_forward`, `layer_compute`, transfer, demand,
  controller-decision, and reserve-state events;
- oracle device hits and both HiCache variants' DRAM-origin hits equal the
  declared reusable token count;
- no fresh suffix is reported as a cache hit;
- zero active-node eviction attempts and zero active-node evictions;
- a late JIT transfer never blocks recomputation and never overwrites the
  recomputed KV publication;
- no partial transfer batch is published as ready;
- nonnegative occupancy and zero final reserved/in-flight/ready balance;
- identical model, dtype, scheduler, context, prefill limits, batch cap, seeds,
  host budget, and total HBM budget; and
- no OOM, retry, fallback, mixed cohort, or trace error.

Because the old ASAP pilot omitted `layer_compute` events and failed its output
equivalence check, its measurements are diagnostic only. The new pilot must
prove both issues are fixed before a full run is eligible.

## 8. Runtime plan and pruning rule

The requested allocation is two hours. The runner enforces a 6,000-second
measurement deadline, leaving 20 minutes for environment checks, startup,
final synchronization, validation, and artifact inventory.

The earlier three-system ASAP pilot took 2,179 seconds. Its old full-study
projection was about 6.1 hours for four batch panels and ten retained trials.
Scaling to three panels and three retained trials gives about 1.37 hours before
calibration and validation. That estimate is approximate because the old pilot
was invalid; the new pilot is the authority.

If the new pilot projects more than 6,000 measurement seconds, prune in this
order:

1. remove the `B=32` panel;
2. remove the transition workload;
3. reduce retained repetitions from 3 to 2; and
4. if the matrix still does not fit, stop and redesign rather than removing a
   system, the small/pressure `K` anchors, or correctness validation.

Never silently skip a scheduled point when the deadline is reached. Stop with
an incomplete status and preserve all raw artifacts.

## 9. Required pilot gate

Before the full two-hour job, run a short pilot on all three systems with:

- `B={1,16,32}`;
- `K={16,256,Kmax(B)}`;
- one untimed warm-up and one retained trial; and
- the `B=16` transition sequence.

The pilot must pass every invariant in Section 7, emit useful stage progress to
stdout, and project the pruned full matrix at or below 6,000 measurement
seconds. A failed pilot blocks the full submission.

## 10. Artifacts and analysis

Raw GPU measurements remain on Vista until synced to the Mac. The run root
contains:

```text
run_manifest.json
calibration/raw_profile.csv
calibration/jit_profile.json
raw/client_rows.jsonl
raw/event_rows.jsonl
pilot_validation.json or full_validation.json
summary.json
inventory.json
logs/
```

After sync, analysis produces:

1. latency and fresh-token throughput versus `K`, with all three systems;
2. paired JIT-versus-HiCache and each-system-versus-oracle gaps;
3. on-time fraction, transfer lateness, and critical-path stall versus `K`;
4. reserve occupancy, capacity deferrals, and eviction/reload behavior;
5. predicted versus realized compute/transfer duration and slack error; and
6. a representative `Kmax,16,Kmax` timeline.

All plots and summaries are derived only from the verified synced raw copy.

## 11. Approval and execution boundary

The implementation provides:

- `scripts/execute_jit_prefetch_study_on_allocated_vista.sh`;
- `containers/vista_jit_prefetch_pilot.slurm` and
  `containers/vista_jit_prefetch.slurm`;
- `benchmarking/jit_prefetch/build_calibration_profile.py`;
- `benchmarking/setup/validate_jit_prefetch_results.py`; and
- `benchmarking/analysis_scripts/analyze_jit_prefetch_study.py`.

Local static checks precede transfer to Vista. The user manually submits both
the pilot and the final Vista job; the agent does not request an allocation or
submit a job.
