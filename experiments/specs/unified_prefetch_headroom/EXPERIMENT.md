# Unified Prefetch Headroom Study

- **Experiment ID:** `unified-prefetch-headroom-v1`
- **Status:** executable MVP specification
- **Primary question:** when reusable KV becomes identifiable, can it be moved
  to HBM before the request needs it without displacing active-request KV?

## Decision and fixed-model gate

Use exactly one model for every measurement in this study:

- model: `Qwen/Qwen2.5-7B-Instruct`
- page size: `16` tokens
- KV dtype: `bfloat16` or `float16`, chosen once and recorded
- KV bytes per page at two bytes per element: `917,504` bytes (`0.875 MiB`)

The run manifest must also record the resolved model revision, tokenizer
revision, engine version, attention backend, tensor parallel size, GPU model,
and GPU clock/power configuration. A result is rejected if any compared run
differs on one of these fields, except for the independent variable named by
the experiment row.

The model name alone is not a sufficient lock. Before combining result roots,
assert equality of the resolved model revision and the measured page bytes.

Existing Mistral-based queue and transfer results are useful pilot evidence,
but they cannot be combined with the Qwen results to make the headline
headroom claim. In particular, a 16-token Mistral block is `2 MiB`, while the
Qwen block above is `0.875 MiB`.

## What “headroom” means

For request `r`, define:

- `D_r`: required reusable blocks not already in HBM
- `t_known,r`: earliest time their identities and source tiers are known
- `t_need,r`: time the request first needs the restored KV
- `W_r = t_need,r - t_known,r`: available prefetch window
- `V_r`: required blocks identifiable at `t_known,r`
- `S_r`: free HBM blocks after reserving space for admitted/active requests
- `T_dma(n, state)`: measured completion time for `n` blocks under the observed
  GPU state, including submission and synchronization overhead

For `D_r > 0`, report the signed components:

```text
visibility_coverage_r = V_r / D_r
time_margin_r       = W_r / T_dma(D_r, state_r) - 1
space_margin_r      = S_r / D_r - 1

if visibility_coverage_r < 1:
    headroom_r = visibility_coverage_r - 1
    limiting_constraint_r = visibility
else:
    headroom_r = min(time_margin_r, space_margin_r)
    limiting_constraint_r = argmin(time_margin_r, space_margin_r)
```

Interpretation:

- `headroom_r >= 0`: all required blocks are visible, transferable on time,
  and fit without consuming the active-request reserve
- `headroom_r < 0`: at least one constraint has a deficit
- the component attaining the minimum names the bottleneck

Also report quantities that are easier to audit:

```text
transferable_r = max n such that T_dma(n, state_r) <= W_r
prefetchable_r = min(V_r, S_r, transferable_r)
coverage_r     = min(1, prefetchable_r / D_r)
```

Do not substitute peak PCIe bandwidth for `T_dma`. Use the measured service
curve so launch overhead and the optimal transfer batch size are retained.

When an actual integrated prefetch is executed, the definitive empirical
metrics are:

- `on_time_coverage = blocks HBM-ready by t_need / D_r`
- `deadline_slack_ms = t_need - timestamp of last required block becoming ready`
- `prefetch_interference = active-work latency with prefetch / without prefetch - 1`

For an incomplete prefetch, report the outstanding block count rather than
inventing a positive deadline slack.

## Consolidated studies

### Study A: fixed-model critical-path calibration

This combines:

- prefill versus decode time as context and batch change
- DRAM-to-HBM time versus KV block count
- DMA fixed overhead and optimal transfer batch size
- attention/DMA interference

Primary pilot matrix:

- prompt tokens: `{512, 2048, 8192}`
- concurrent sequences: `{1, 8}`
- output tokens: `32`
- transfer blocks: `{1, 8, 32, 64}`
- GPU state: `{idle, prefill, decode, mixed}`
- repetitions: `3` after `2` warmups

Required measurements:

- per-request prefill, decode, TTFT, and inter-token latency
- H2D submission, start, completion, bytes, effective GB/s, and blocks/s
- no-copy active-work latency and active-work latency during copy
- `T_dma(n, state)` from wall-clock and CUDA events

Plot:

1. prefill and decode time versus prompt tokens, faceted by concurrency
2. `T_dma` versus blocks, faceted by GPU state
3. active-work slowdown versus transfer blocks

The primary metric is end-to-end model timing. Attention-operator time per
block is a supporting Nsight panel; it must not replace real-model prefill or
decode time in the headroom equation.

### Study B: information-to-deadline window

This combines:

- whether reuse is known at queue entry or later
- how long is available to prefetch
- when the prefetch should be issued

Instrument these timestamps for every request:

1. client submission
2. runtime queue entry
3. request tokenization complete
4. reusable block identities known
5. source-tier lookup complete
6. prefetch submitted
7. first and last requested blocks HBM-ready
8. batch admission / execution start
9. first consumption of restored KV, if observable

Use the first-consumption timestamp as `t_need`. For the four-hour MVP, use
execution start as a conservative deadline if first consumption is not
observable. Never use fabricated arrival timestamps in place of runtime
timestamps.

Run one steady and one bursty arrival pattern at concurrency `8`, with the
same request order and reuse trace. Report distributions of:

- `t_known - queue_entry`
- `t_need - t_known`
- queue residence
- lookup time
- observed on-time coverage and deadline slack when integrated prefetch exists

The first plot should be a request-level timeline. It answers directly whether
the current stack knows the reusable blocks at queue entry or only during a
later lookup stage.

### Study C: HBM buffer versus concurrency

This combines:

- prefetch-buffer capacity versus concurrency
- how many blocks should be requested

At each event above, record:

- total HBM KV capacity
- active/admitted-request KV blocks
- resident prefetched blocks
- evictable blocks
- free blocks

For the MVP, compare concurrency `{1, 8}` with an explicit active-request
reserve. Do not vary the model, workload content, request order, page size, or
GPU memory configuration.

Report:

- `space_margin`
- prefetch coverage
- admission delay
- OOM/eviction count
- active-request TTFT and decode slowdown

This distinguishes a bandwidth-feasible prefetch from a capacity-feasible
one. The existing pilot suggests this distinction matters: transfer bandwidth
was ample while immediate HBM room was limited.

### Engineering prerequisite: workload-fabricator reliability

Treat this as a validity gate, not another experimental axis. Every fabricated
workload must fail closed unless all checks pass:

- exact model id and resolved revision match the study lock
- tokenizer revision matches the model lock
- `page_bytes` is recomputed from the locked model shape and KV dtype
- request count, unique pages, reuse accesses, and first-touch counts match the
  manifest audit
- repeated pages actually exist when reuse is requested
- target context lengths are checked after runtime tokenization
- arrival timestamps are monotonic and concurrency/load declarations are
  internally consistent
- workload and run manifests are content-hashed and linked
- rerunning with the same seed produces byte-identical workload artifacts

Unknown model profiles must be an error for canonical runs; the current
generic 7B fallback is acceptable only for exploratory workloads.

## Four-hour MVP

The minimum defensible EOD result is a characterized prefetch opportunity,
not a full prefetch-policy evaluation.

### 0:00-0:30 — freeze and validate

- choose the machine and fixed software environment
- resolve and record the Qwen model/tokenizer revisions
- verify `page_tokens=16` and `page_bytes=917,504`
- select one existing repeated-prefix workload and validate real reuse
- run one warmup and one smoke-test request

Stop if the model/revision/page-byte gate fails.

### 0:30-1:30 — critical-path calibration

- run the small prefill/decode matrix for context `{512, 2048, 8192}` and
  concurrency `{1, 8}`
- run the H2D sweep for `{1, 8, 32, 64}` blocks under idle and mixed serving
- use three measured repetitions

If time is tight, keep idle and mixed; drop the synthetic prefill-only and
decode-only states before dropping real-model timing.

### 1:30-2:30 — queue visibility and window

- replay 16-32 requests at concurrency `8`
- run one steady and one bursty schedule
- capture queue entry, reuse-known, lookup-complete, and execution-start times
- verify 100% timestamp coverage before analysis

### 2:30-3:15 — compute headroom

For every request, join the runtime timestamps, required block count, HBM free
space, and Qwen-specific `T_dma` curve. Compute the three margins, limiting
constraint, predicted coverage, and—if a real prefetch was issued—observed
coverage and deadline slack.

### 3:15-4:00 — validate and report

Produce only three headline figures:

1. prefill versus decode across context/concurrency
2. Qwen DRAM-to-HBM service curve with the observed queue windows overlaid
3. per-request headroom, colored by limiting constraint

Required headline table columns:

```text
request_id
model_revision
required_nonresident_blocks
visible_blocks_at_decision
window_ms
transferable_blocks
free_hbm_blocks_after_reserve
visibility_coverage
time_margin
space_margin
headroom
limiting_constraint
predicted_coverage
observed_on_time_coverage
deadline_slack_ms
```

The EOD conclusion must have one of these forms:

- “At least X% of requests have non-negative prefetch headroom; the limiting
  constraint is Y.”
- “The current instrumentation cannot determine headroom because timestamp Z
  is missing.”

Do not convert a modeled transfer envelope into an observed prefetch-success
claim.

## Prefetch rule derived from the measurements

The first policy candidate should be a consequence of the service curve, not
an independently tuned heuristic:

```text
issue_time = earliest time block identity and source tier are known
budget_ms  = t_need - now - safety_guard_ms
time_cap   = max n such that T_dma(n, observed_state) <= budget_ms
space_cap  = free_HBM_blocks - active_request_reserve_blocks
issue_blocks = min(visible_required_blocks, time_cap, space_cap)
```

Choose the transfer batch size that minimizes completion time for
`issue_blocks`; do not automatically choose the batch with the highest GB/s.
Start with a safety guard equal to the larger of the p95 DMA submission delay
and one scheduler tick. Evaluate the rule only after the descriptive MVP is
valid.

## Deferred work

These are follow-ups, not requirements for the four-hour answer:

- layer-level first-consumption deadlines and pipelined KV loading
- isolated attention-operator scaling per block
- SSD-to-DRAM-to-HBM service curves
- larger context, batch, and arrival-rate matrices
- policy comparisons and adaptive safety guards
