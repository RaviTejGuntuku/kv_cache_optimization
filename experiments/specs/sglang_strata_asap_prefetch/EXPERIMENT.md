# Matched SGLang HiCache headroom study

## Status

### Planned rho follow-up (2026-10-05; not implemented or launched)

The next study sweeps rho={0.5,0.6,0.7,0.8,0.9}. The fixed-50% workload
and launch contract documented below describe the existing implementation, not
an already-ready rho sweep. A fresh pilot must validate the new workload and
measurement paths before a main run; the previous pilot is insufficient.

Keep reusable K fixed across rho and choose fresh F approximately as
K*(1-rho)/rho, rounding to runnable token/page granularity and recording both
target and realized reuse. Retain B={1,4,16,32}, monotonic and big-small-big
ordering, ten retained repetitions and two warmups, and only the matched
HBM Oracle/HiCache arms. Use the common capacity-safe K range across all rho
values for each B, so changing rho does not silently change the comparison
matrix. Keep independent request prefixes and audit realized cache sources;
incidental intra-batch sharing remains a reported condition, not an automatic
cancellation. Adding rho must update trial identities, manifests, capacity
calculations, expected token counts, validators and plot grouping together.

The decision is whether better prefetch timing has useful recoverable latency,
not whether any workload can be made to exhibit an Oracle gap. Maintain the
measurements below and add/verify the following diagnostic evidence before
claiming causal attribution:

| Measurement quantity | Units | How to measure | How to interpret |
|---|---|---|---|
| Paired headroom with uncertainty | ms and latency reduction % | Pair identical workloads/repetitions; report a confidence interval and define reduction as (HiCache-Oracle)/HiCache. | Sets an optimistic ceiling for this intervention, not a promised prefetch improvement. |
| Transfer submission and execution delay | ms/descriptor | Correlate eligible-known work, reservation, CPU submission, GPU start, completion and demand markers. CPU and GPU intervals stay on their respective clocks unless explicitly correlated by a profiler. | Distinguishes late decisions from device queueing and transfer service time. |
| Available lookahead | ms and bytes | Record when a successor's identity and reusable blocks actually become known relative to its demand. | Earlier fetching is actionable only when the required information was available. |
| Admission-to-completion attribution | ms/cohort | Correlate CPU/CUDA timelines on a small diagnostic subset; retain unclassified gaps. Do not sum overlapping GPU/CPU intervals or infer compute from layer envelopes alone. | Separates KV waiting from scheduler/preparation gaps, GPU execution and completion-observer overhead. |
| Transfer/compute interference | matched GPU kernel durations | Compare the same identified kernel and shape across paired arms on selected diagnostic points, alongside overlap. | Slower computation during fetching may indicate contention; it is not established by a layer-duration difference alone. |
| Instrumentation perturbation | ms and relative change | Compare separately labeled traced and minimally instrumented diagnostic repetitions with matched inputs. Never pool profiler samples into primary timing results. | Tests whether tracing itself creates the apparent headroom. |

The current analyzer already has event-based deadline, stall, traffic,
controller, and buffer summaries. It does NOT yet establish a complete causal
latency breakdown or an executable improved-prefetch policy. In particular,
resolve substantial latency-gap versus measured-stall discrepancies before
attributing those gaps to prefetch scheduling. Missing-KV-at-demand evidence
is transfer-descriptor-granular, not partially completed token visibility.

Decision rules (proposals to agree before the main run):

- Use 10% admission-to-completion latency reduction as an initial practical
  target, reporting absolute milliseconds and uncertainty as well. If the
  upper confidence bound on Oracle headroom stays below this target throughout
  the tested range, deprioritize prefetch scheduling for this configuration.
  This is not a universal conclusion about other models, tiers or hardware.
- Large headroom plus late submissions, available lookahead and spare capacity
  motivates a small earlier-submission/lookahead ablation with identical bytes,
  inputs, kernels and cache budgets. Keep this separate from the two-arm sweep;
  observe an actual latency improvement before claiming recoverability.
- Large headroom dominated by bandwidth or transfer/compute contention motivates
  reducing traffic, transfer overhead or interference, rather than just starting
  the same transfers earlier. Capacity pressure instead motivates admission or
  buffer-management work.
- Large headroom without corresponding KV waiting is unresolved: investigate
  host overhead, instrumentation and timeline attribution, not prefetch tuning.
- Report all cells and distinguish monotonic from transition results. Synthetic
  cells have no known production frequency; do not infer a deployment-wide
  benefit by averaging them or selecting only favorable transition cases.

Keep same-clock primary timing, all-prompt-token throughput, actual FA3 dispatch,
output agreement, exact cohorts/layers, cache-source checks, no timed Oracle
H2D, complete matrices, byte conservation and finalized zero-balance traces.
The pilot must cover every rho and B plus transition boundaries and project
main duration. A specific GPU session, price and runtime budget require fresh
approval; no provisioning is authorized merely by this spec update.

### Existing fixed-50% implementation

Comparison implementation updated for `hicache_residency_pair.v2`.
Pilot runpod-paired-pilot-20260929T2331Z passed runtime and local post-sync
validation (220 retained trials; 75 checksum-verified artifact files).
The user authorized the expanded main study on 2026-09-30, with a four-hour
execution cutoff plus setup. All 49 local regression tests passed before launch.
The prior three-system measurements are historical, invalid for primary latency,
and cannot qualify as the pilot for this version.

Primary latency now uses CPU-monotonic admission and host-observed CUDA
completion, not subtraction across CPU/CUDA clocks. The main run must satisfy
the same runtime and post-run checks; a passing pilot does not waive them.

## Question and controlled comparison

How much overhead remains when reusable KV must be fetched from host DRAM,
compared with having that same KV resident in HBM when needed?

Exactly two arms run the same SGLang build:

| Setting | HBM Oracle | SGLang HiCache |
|---|---|---|
| Model | Qwen/Qwen2.5-7B-Instruct | Same |
| Prefill attention | FlashAttention 3 (`fa3`) | Same |
| Decode attention | FlashInfer (`flashinfer`) | Same |
| Model / KV dtype | bfloat16 / auto | Same |
| Hierarchical cache | Enabled | Enabled |
| Host budget | 80 GB | Same |
| Write policy | write_through | Same |
| Transfer backend / layout | kernel / layer_first | Same |
| Scheduler | FCFS; max_running_requests=B | Same |
| Page size | 16 tokens | Same |
| Graph policy, seed, HBM budget | Common launch arguments | Same |
| Reusable KV before measurement | Retained in HBM | Device copy evicted; retained in host DRAM |

LMCache is excluded from launch selection, workload enumeration, paired
validation, and newly generated comparison plots. Existing runtime images may
still contain its dependency and historical instrumentation; it is never enabled.

The Oracle still computes every fresh token and attends over the reusable
prefix. Both arms use HiCache's cache/controller and write-back path. The
experimental intervention is untimed device eviction in the HiCache arm.

Explicit backend flags pin the attention implementation family in both arms.
They do not prove identical GPU launch shapes or dispatch on hardware; the fresh
pilot must check actual shapes/cache hits and runtime evidence before making a
strict kernel-equivalence claim.

## Workloads

Keep synthetic lane-specific prefixes and suffixes, fixed 50% reuse, and
`F=K`. K and F are not independently crossed.

- B={1,4,16,32}.
- Full monotonic ladder K={16,32,64,128,256,512,1024}, clipped at
  Kmax(B), with Kmax(B) appended if distinct. The reduced four-hour
  anchor profile is disabled in the RunPod entry point.
- Approved expanded main transition: start at Kmax, then alternate each
  smaller value in {16,64,256} with Kmax (omit values >= Kmax).
  RunPod selects this with SHORT_TRANSITION=0; its default short profile
  remains Kmax,16,Kmax for pilots.
- Two warm-ups and ten retained repetitions.
- Kmax is constrained by context, per-batch prompt budget, host capacity,
  and HBM capacity for the complete prepared Oracle cohort.
- Reusable prefixes are constructed independently per lane/repetition/position.
  Incidental sharing is reported, not an automatic cancellation condition.

The old run used Kmax=1008 for B=1,4 and Kmax=256 for B=16.
Those are historical values, not permission to ignore the new whole-sequence
Oracle capacity check.

With the current 32768-token context and 131072-token batch prompt cap, the
expected upper bounds are 1008 blocks/request at B=1,4, 256 at B=16, and
128 at B=32; HBM/host checks can reduce these further. Additional runtime
adds intermediate K points and B=32, but does not enlarge memory or context.
At 50% reuse, total prompt length is 32*K tokens/request. Increasing the
largest K beyond these limits requires separately validating a larger context
or batch prompt cap on the GPU, including activation memory.

The pilot must cover all four B values and project the expanded ladder using
the B_1_4_16_32_short_transition profile. A reduced-profile pilot cannot unlock
this full study.

## Matched preparation and execution

1. Flush both arms before the same preparation cohort.
2. Seed identical prefixes in the same order for both arms.
3. Use the research setup endpoint to wait for an idle scheduler and drain
   outstanding host writes in both arms. Oracle requests retain_device=true;
   HiCache performs device eviction after the same drain.
4. Submit the same monotonic measurement groups. For transitions, seed the
   complete sequence first in both arms, then use the same ordered submission
   and one-successor lookahead procedure. Do not insert Oracle seeds between
   measured requests.
5. Reject an Oracle host hit or a HiCache device hit that violates the declared
   initial residency. Check identical fresh and reused token counts, inputs,
   outputs, and exact layer-zero cohorts.
6. Save resolved server settings for every workload. Missing or different
   required backend/cache settings fail before measurement. Compare resolved
   configuration across both arms at final validation.

A complete prepared Oracle sequence must fit within the safe HBM token budget.
Fail before measuring if it does not; never silently substitute an Oracle fetch
or change only one arm's workload.

## Measurements

| Measurement quantity | Units | How we will measure | How to interpret |
|---|---|---|---|
| **Hidden fetch fraction** | `%` of H2D service time | Intersect each reusable-KV H2D interval with the union of useful GPU-compute intervals, count each transfer once, and divide hidden time by total H2D service time. | Higher means the workload provides more opportunity to interleave fetching with compute. |
| **Exposed fetch fraction** | `%` of H2D service time | `100% - hidden_fetch_fraction`. | Higher means more fetching remains visible and may cause stalls. |
| **Request-layer deadline success** | `%` of request-layer demands | Check whether every required reusable block is ready before that request-layer starts compute. Report cross-request layer 0 separately from interior layers. | Higher means prefetching delivered complete KV on time. |
| **Missing KV at demand** | blocks, tokens, and GiB per request-layer | Match the layer demand marker to its H2D descriptor. A descriptor is atomic in this implementation: all its required bytes are missing when its GPU completion is after demand, otherwise zero are missing. | Measures the severity of a miss, not merely whether one occurred. |
| **Critical-path KV stall** | `ms` and `%` of prefill time | Measure time from attempted compute start until all demanded KV is ready, counting concurrent lane waits once on the batch critical path. | Direct user-visible penalty caused by late KV. |
| **Prefill latency** | `ms` per homogeneous request cohort | CPU-monotonic time from scheduler admission to observing the synchronized CUDA completion event after logits. Also report embedding-to-logits CUDA duration separately. | Includes admitted preparation, KV stalls, and a small host wake-up overhead; excludes queueing before admission, HTTP time and decode. Never divide cohort latency by `B`. |
| **Prefill throughput** | total prefilled `tokens/s` | Divide `B * (K + F) * 16` by admission-to-completion seconds. Include reused and freshly computed prompt tokens. Fresh-only and reused-only rates remain secondary breakdowns. | Effective prompt-serving throughput; the primary numerator includes all prompt tokens, not only newly computed KV. |
| Reusable workload volume | blocks, tokens, and GiB/request | Read declared `K` from the manifest and convert it using the measured KV bytes per token. | The x-axis: how much reusable KV must participate in the request. |
| Realized reuse | blocks, tokens, and `%` of prompt | Reconcile requested objects with backend cache-hit and transfer evidence. | Confirms the system actually reused the intended KV instead of recomputing it. |
| Fresh compute volume | blocks, tokens, and `%` of prompt | Count prompt blocks not served from the intended cache tier. | Indicates how much full prefill computation is available while successor KV is fetched. |
| Deadline slack | `ms/request-layer` | `compute_start - all_required_KV_ready`; report distribution and p5/median/p95. | Positive slack is spare interleaving margin; negative slack is lateness. |
| **Oracle latency gap** | `ms` and `%` | Pair each system trial with the same HBM-oracle workload and subtract latency. | Remaining performance headroom after removing required H2D from the timed path. |
| **Oracle throughput gap** | `tokens/s` and `%` | Pair each system trial with the same HBM-oracle workload and compare throughput. | Remaining serving-capacity headroom. |
| Read-buffer occupancy | instantaneous GiB; mean, time-weighted p95, and peak | Reconstruct bytes in `RESERVED`, `IN_FLIGHT_H2D`, and `READY_NOT_CONSUMED` from state transitions. | Shows how much HBM the prefetcher occupies at each instant and whether it approaches capacity. |
| Reservation byte-time | `GiB*ms` | Integrate total read-buffer occupancy over time. | Measures cumulative HBM capacity denied to other work. |
| Early-resident byte-time | `GiB*ms` | Integrate `READY_NOT_CONSUMED` bytes over time. | High values mean KV arrived early and occupied HBM without being used yet. |
| Write-buffer occupancy | instantaneous GiB and `GiB*ms` | Reconstruct and integrate bytes in `IN_FLIGHT_D2H`. | Shows write-back pressure separately from read-prefetch pressure. |
| H2D traffic | GiB/request and GiB/batch | Sum completed host-to-HBM transfer descriptors and identify repeated node/layer loads; record the RunPod node's GPU interconnect topology. | Reveals transfer cost and repeated movement. Label it PCIe only when the selected node topology confirms PCIe. |
| D2H traffic | GiB/request and GiB/batch | Sum completed HBM-to-host write-back descriptors and identify whether the written object is later reused. | Quantifies cache-population cost and background write pressure. |
| Transfer-size distribution | KiB or MiB/transfer | Record bytes per completed H2D and D2H descriptor; plot histogram/CDF plus p50, p95, and maximum. | Shows whether traffic consists of many small inefficient transfers or large coalesced transfers. |
| Effective transfer bandwidth | `GiB/s` | Divide completed descriptor bytes by GPU-event transfer duration; report H2D and D2H separately. | Distinguishes insufficient bandwidth from poor scheduling. |
| Traffic amplification | `(all H2D + all D2H) / useful H2D bytes` | Match demand descriptors to obtain useful H2D bytes. Report unused-prefetch and reload bytes as subsets of H2D rather than adding them twice. | Values well above 1 indicate wasted movement or churn. |
| Reload/thrash traffic | GiB, reload count, and reloads/useful block | Track blocks evicted and subsequently fetched again within the measured workload. | Direct evidence of cache thrashing. Repeated movement without additional useful reuse is bad. |
| Capacity deferrals | count and `%` of prefetch decisions | Count prefetches postponed because no safe HBM destination was available. | Indicates buffer pressure is preventing otherwise useful overlap. |
| Transfer queue depth | descriptors and GiB outstanding | Sample queued plus in-flight transfer descriptors at every prefetch decision. | Sustained growth indicates arrival demand exceeds transfer service capacity. |
| Transfer-kernel runtime | `ms/launch` and `ms/batch` | Use timing-enabled CUDA events around each Strata/HiCache transfer kernel. | Quantifies GPU time spent moving KV. |
| Controller overhead | `us/decision` and `ms/batch` | Use CPU monotonic timestamps around descriptor construction, reservation, and submission. | Separates software scheduling cost from transfer and compute cost. |
| End-of-run buffer balance | bytes, expected `0` | Reconcile all aggregate state transitions after synchronization. | Nonzero occupancy means missing events, leaked reservations, or incomplete write-back and invalidates the run. |


## Validation workflow

1. Before provisioning: run contract, measurement, runner, analysis and validator
   tests; apply the pinned patches to a clean upstream checkout. Verify exact
   runtime versions, identical arm settings and the two-arm workload definition.
2. During each measured cohort: fail immediately on split/merged cohorts, missing
   admission/completion, wrong actual FA3 backend/version, wrong batch size or
   wrong fresh-token count. Cache-source validation requires exactly the intended
   reusable tokens in HBM for Oracle and host DRAM for HiCache.
3. After runtime: require complete declared trials, no duplicates, identical
   outputs, exact per-lane layer coverage, valid GPU-only demand/transfer/occupancy
   timing, matched transfer descriptors, no timed Oracle H2D, nonnegative buffer
   states and zero final balances. Useful byte attribution is applied once.
   Before terminating each idle server, explicitly drain background writes and
   close its trace through the research control endpoint. Require a final
   successful idle-only response, waiting at most 120 seconds for transient
   scheduler cleanup; a returned inference response does not imply full idle.
   Other errors remain fatal. Require a final
   `trace_finalized` marker with zero pending CUDA events; SIGTERM alone does not
   guarantee that a worker's daemon trace collector writes its final records.
4. Compare at least five repetitions per paired point. Flag a reversed Oracle
   latency bound when the lower 95% paired-difference bound exceeds both 0.5 ms
   and 3% of Oracle latency. This is an experimental validity alarm, not a reason
   to change or clamp results. Equal token counts imply the corresponding inverse
   throughput ordering. Report uncertainty even when the check passes.
5. Sync raw artifacts to the Mac and rerun validation before analysis. A raw-folder
   path cannot bypass failed measurement validation. Only then report pilot
   status and measured main-study runtime projection; do not auto-launch main.

Read-buffer reservations use a dedicated CUDA timing stream before publishing
the load to its worker; this avoids mixing CPU and GPU clocks. The measured
reserved interval begins at that marker (just after allocation). This tracing
adds a small synchronization cost. A separate trace worker observes primary
completion; the scheduler does not synchronize at the measurement boundary.
This adds observer wake-up overhead to both arms. Backend-class/version evidence verifies dispatch selection,
not instruction-level equality of every GPU kernel launch.

The existing fail-closed timing validator stays enabled. Do not bypass it by
analyzing the raw subdirectory or accepting a weaker analysis-only validation.
No historical pilot may unlock this study: the launcher requires the new
comparison-contract identifier and exactly the two selected arms.

## Runtime and artifacts

The user has authorized a broader sweep and more study time; its actual runtime
has not yet been measured. The launcher retains a configurable safety ceiling
(MAX_FULL_SECONDS, default 10800 seconds) pending a new pilot projection; this
is not a promise that the expanded study fits three hours. Keep the timeout and
RunPod lifecycle guard active. GPU execution requires the applicable session
approval. A fresh pilot must validate the new contract and corrected measurements
before the main study.

Preserve raw GPU measurements, manifests, configuration, and validation reports;
sync and verify them on the Mac before generating figures. Invalid runs remain
invalid even when individual diagnostic plots can be produced.

## Implementation entry points

- `scripts/run_asap_prefetch_main_on_runpod.sh`
- `scripts/execute_asap_prefetch_study_on_allocated_vista.sh`
- `benchmarking/asap_prefetch/contract.py`
- `benchmarking/runners/run_asap_prefetch_study.py`
- `benchmarking/setup/validate_asap_prefetch_results.py`
- `benchmarking/setup/validate_asap_prefetch_runtime.py`
- `benchmarking/analysis_scripts/analyze_asap_prefetch_study.py`
