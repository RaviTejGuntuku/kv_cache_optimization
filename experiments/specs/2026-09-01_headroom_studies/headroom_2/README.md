# Headroom Study 2: Maximum Compute Overlap and DMA

- **Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Hardware:** the same 96 GiB Vista GPU as Headroom Study 1
- **GPU-job budget:** 0.75-1.5 hours

## Question

This study asks:

> During the maximum computation window available for one-layer-ahead prefetching, how many reusable KV blocks can move from Grace DRAM to HBM before they are needed?

It requires two measurements:

1. the distribution of maximum compute-overlap time per reusable KV block; and
2. H2D and D2H DMA latency, bandwidth, and model interference as a function of transferred blocks.

H2D (Grace DRAM to HBM) determines prefetch headroom and is the primary direction. D2H (HBM to Grace DRAM) measures eviction cost. Sweep the directions independently; do not add an artificial simultaneous bidirectional transfer.

The study measures physical headroom. It does not implement a prefetch scheduler or decide whether the transferable blocks belong to a current or future request.

## Extension: K-dependent compute and memory overlap

### Goal

The original study measures one compute-window distribution at a fixed workload size and sweeps only the size of a separate DMA request. This extension adds a matched workload-size sweep so that compute and memory cost can be compared as functions of the same logical KV-block count `K`.

Measure three primary curves:

1. `C_fresh(K)`: layer-14-entry to layer-15-attention time when `K` blocks are fresh and must be computed normally;
2. `C_reused(K)`: the same boundary time when `K` historical blocks are reused from an already materialized KV cache; and
3. `D_h2d(K)`: Grace-DRAM-to-HBM time for the layer-15 K/V belonging to `K` logical blocks.

The objective is to derive an empirical overlap model that answers:

> For a workload with `K` blocks, how much required KV movement can be hidden behind useful model computation without delaying layer-15 attention or materially slowing the computation itself?

This extension characterizes what is physically possible. It does not by itself claim an MFU improvement. A prefetch policy derived from these curves must subsequently be evaluated end to end with achieved FLOPs, GPU-active time, request latency, and throughput before claiming higher MFU.

Run the complete extension on one locked GPU platform; do not combine Vista and RunPod points in one fitted curve. The original 0.75-1.5-hour budget does not apply automatically to this larger sweep. Use the extension pilot to estimate and record the full-run cost before launch.

### Meaning of K

For all three primary curves:

```text
K = number of logical KV blocks
1 block = 16 tokens
layer-15 H2D bytes = K * 32 KiB
```

Use the same `K` values for the three curves wherever the model context limit permits. The compute sweep cannot exceed the maximum runnable model sequence, while the DMA-only sweep may retain larger points needed to expose bandwidth saturation. Never compare a compute point and a DMA point as if they represented the same workload unless their `K` values match.

The shared compute/DMA grid must include every power of two from 1 through the largest runnable `K`, plus the exact largest runnable `K` when it is not a power of two. Determine that maximum with a capacity pilot and record it rather than silently truncating the sweep.

### Fresh-KV condition: `C_fresh(K)`

For each `K`:

1. run one uncached `B=1` prefill containing exactly `K * 16` measured active tokens;
2. require zero prefix-cache hits and zero LMCache-retrieved tokens for those blocks;
3. record a CUDA event at layer-14 entry;
4. execute the normal layer-14 computation and all layer-15 work required before attention, including fresh projections; and
5. record a CUDA event immediately before layer-15 attention begins.

`C_fresh(K)` is the elapsed CUDA-event time between those events. The `K` blocks are active tokens in this condition, so their layer normalization, projections, attention, output projection, MLP, and residual work execute normally where applicable.

### Reused-KV condition: `C_reused(K)`

For each `K`:

1. preseed exactly `K` historical blocks and verify their required layer-14 and layer-15 K/V are resident in HBM;
2. append one fixed 16-token active-query block so the model executes a forward pass;
3. require a verified HBM prefix hit for all `K` historical blocks and zero LMCache retrieval during the compute-only timing;
4. record the same layer-14-entry and pre-layer-15-attention CUDA events used by the fresh condition; and
5. do not inject the controlled test DMA during this compute-only measurement.

`C_reused(K)` is the elapsed time between the identical boundaries. The historical blocks participate as cached K/V in attention but are not passed through Q/K/V projection, layer normalization, output projection, or MLP again. Only the fixed active-query block receives normal per-token computation.

The fresh and reused conditions intentionally represent different operational regimes. They are not a causal A/B comparison with identical active-token shapes. Report the exact active-query and historical-token counts beside every sample so this distinction cannot be lost during analysis.

### Why the terminal cached block may be recomputed

The KV cache stores the attention keys and values produced for earlier tokens. It does **not** store the final hidden state or the vocabulary logits produced from that hidden state. To generate the first output token, the engine needs logits for the final prompt position.

If a cache hit covered every prompt token, the request would execute no prompt token through the model. The engine would have valid K/V for attention but no newly produced final hidden state to pass through the language-model head, and therefore no logits from which to sample the first output token. vLLM prevents this by limiting a full-prompt cache hit to at most:

```text
prompt tokens - 1
```

Logically, only the final prompt token needs to run again. In vLLM 0.11.2, however, prefix-cache hits and slot allocation are block-aligned. With the 16-token block size used by this study, a block-aligned prompt of `R` tokens therefore has this maximum accepted full-prompt hit:

```text
maximum cached tokens
    = floor((R - 1) / 16) * 16
    = R - 16                 when R is divisible by 16
```

Consequently, the final 16-token block is scheduled for recomputation even though only its last token is logically required to regenerate the terminal hidden state and logits. The block's cached K/V may already exist and be correct; this is a block-granularity limitation, not KV corruption or a genuine capacity miss. vLLM's implementation documents both the `prompt_length - 1` cap and the resulting whole-block recomputation in [`kv_cache_manager.py` at v0.11.2](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py#L195-L201).

This rule applies only when the cache hit would otherwise consume the **entire prompt**. If the cached history is followed by an uncached active-query suffix, that suffix already executes through the model and produces the hidden state and logits for the final prompt token. There is then no logits-related reason to discard the last historical cache block.

That distinction matters here:

- the original Headroom 2 workload has reusable history followed by an equally large active-query suffix, and the completed RunPod run reported all 12,960 historical tokens as cached;
- the extension's reused condition has `K` cached historical blocks followed by one fixed uncached active-query block, so all `K` historical blocks are expected to hit; and
- a `K - 1` historical-block hit in that extension must be recorded and diagnosed rather than automatically attributed to the terminal-token rule.

When reporting cache coverage, state separately the logical reusable history, the accepted historical cache hit, and the uncached suffix. Do not subtract one block from `K` unless the terminal-token rule actually falls inside the cached region for that request shape.

### DRAM-to-HBM condition: `D_h2d(K)`

For each shared `K`:

1. allocate `K * 32 KiB` in pinned Grace DRAM and an equal destination in HBM;
2. issue one asynchronous H2D copy on the dedicated copy stream at layer-14 entry;
3. measure enqueue time and CUDA-event completion time;
4. validate the copied contents outside the timed interval; and
5. record whether the copy completes before the matching layer-15-attention deadline.

Measure H2D under both matched model-active regimes:

- `D_h2d,fresh(K)`, concurrent with the fresh workload used for `C_fresh(K)`; and
- `D_h2d,reused(K)`, concurrent with the reused workload used for `C_reused(K)`.

Also retain an idle-GPU H2D reference, `D_h2d,idle(K)`, to separate hardware transfer behavior from model contention. The model-active measurements are primary when deriving a prefetch policy.

Pair every model-active DMA trial with a nearby no-test-DMA control using the identical condition, `K`, tokens, cache state, and request shape. Randomize or alternate fresh/reused and control/treatment order within each `K` to limit thermal, clock, and ordering drift.

### Derived overlap functions

For regime `r` in `{fresh, reused}`, derive these quantities from paired samples rather than only from independently aggregated medians:

```text
compute window:       C_r(K)
concurrent H2D time:  D_h2d,r(K)
prefetch slack:       S_r(K) = C_r(K) - D_h2d,r(K)
exposed DMA stall:    E_r(K) = max(0, D_h2d,r(K) - C_r(K))
hidden-time fraction: H_r(K) = min(1, C_r(K) / D_h2d,r(K))
deadline success:     P_r(K) = Pr[D_h2d,r(K) <= C_r(K)]
compute inflation:    I_r(K) = (C_with_dma,r(K) - C_control,r(K)) / C_control,r(K)
```

Interpretation:

- positive slack means the complete layer-15 transfer fits within the measured compute window;
- exposed DMA stall estimates the transfer latency that cannot be hidden;
- hidden-time fraction equals one only when the entire transfer fits;
- deadline success captures variance that a median-only comparison hides; and
- compute inflation prevents a contending copy from being counted as free overlap merely because it lengthened the deadline.

Report two empirical prefetch limits for each regime:

- **typical limit:** largest `K` with deadline success at least 50% and median compute inflation at most 2%;
- **conservative limit:** largest `K` with deadline success at least 95% and p90 compute inflation at most 2%.

The 2% interference threshold is a declared policy tolerance, not a hardware constant. Preserve the raw curves so a scheduler study can evaluate other tolerances.

### MFU-oriented use

Use the measured functions to choose a prefetch batch size and issue distance that minimize exposed DMA stall while respecting the interference limit:

```text
choose K and issue point to minimize E_r(K)
subject to P_r(K) >= target reliability
       and I_r(K) <= interference tolerance
       and temporary HBM bytes = K * 32 KiB
```

This produces a physical feasibility bound for pipelining compute and KV movement. A later scheduler experiment should compare the selected policy with no prefetch and eager prefetch, then report achieved MFU, SM activity, memory-engine activity, request latency, and throughput. Increased overlap alone is not sufficient evidence of increased MFU.

### Repetitions and invariants

For each `K` and each fresh/reused regime:

- run at least 10 untimed warm-ups;
- collect at least 100 compute-only samples;
- collect at least 30 paired control/treatment DMA samples;
- retain every raw sample rather than only percentiles; and
- report mean, median, standard deviation, p10, and p90.

The extension is valid only if:

- fresh samples have exactly `K` active blocks and no cache hit;
- reused samples have exactly `K` historical cache-hit blocks plus the fixed one-block active query;
- reused historical blocks are never recomputed;
- compute-only samples contain no controlled DMA;
- H2D bytes equal `K * 32 KiB`;
- CUDA timing boundaries are identical across conditions;
- the attention backend, kernel configuration, chunking policy, scheduler limits, clocks, and power limit remain fixed;
- all points used in one fitted curve come from the same GPU model and host-memory interconnect;
- control and treatment request shapes and cache states match exactly within every pair;
- transfer contents validate successfully; and
- all raw timestamps are monotonic and recompute the saved derived metrics exactly.

### Required extension graphs

#### Compute and H2D time versus K

- **x-axis:** `K` logical KV blocks, log2 scale;
- **y-axis:** elapsed time in milliseconds, log scale when needed;
- **curves:** `C_fresh(K)`, `C_reused(K)`, `D_h2d,fresh(K)`, and `D_h2d,reused(K)`;
- **reference:** `D_h2d,idle(K)` as a lighter secondary curve; and
- **variation:** p10-p90 band around each median.

Use separate fresh and reused panels if five curves in one panel reduce readability. The compute and H2D curves must share axis limits so their intersections are visually meaningful.

#### Overlap feasibility versus K

- **x-axis:** `K` logical KV blocks, log2 scale;
- **panel A:** prefetch slack `S_r(K)` in milliseconds, with a zero reference line;
- **panel B:** deadline-success probability `P_r(K)`;
- **panel C:** compute inflation `I_r(K)`;
- **curves:** fresh and reused regimes; and
- **markers:** typical and conservative prefetch limits.

#### MFU policy table

For every shared `K`, report the fresh and reused median compute window, median concurrent H2D time, p10-p90 ranges, median slack, deadline-success rate, compute inflation, exposed stall, and required temporary HBM bytes. This table is the direct input to the later prefetch-scheduler optimization.

### Extension outputs

```text
raw/compute_vs_k.jsonl
raw/h2d_vs_k.jsonl
analysis/compute_h2d_vs_k.csv
analysis/compute_and_h2d_time_vs_k.png
analysis/overlap_feasibility_vs_k.png
analysis/mfu_prefetch_policy_table.csv
```

The extension requires its own pilot and machine-readable validation report before a full sweep. The pilot must include the smallest `K`, at least one middle point, and the maximum planned compute `K`; prove fresh misses, reused HBM hits, correct byte counts, identical timing boundaries, real copy/compute overlap, and exact recomputation of all derived quantities.

### Extension implementation and execution

The extension is implemented separately from the original fixed-workload study so the two measurement contracts cannot be mixed accidentally:

```text
benchmarking/runners/run_headroom_2_extension.py
benchmarking/analysis_scripts/analyze_headroom_2_extension.py
```

With the default `max_num_batched_tokens=32768`, the shared maximum is `K=2047`: the reused condition needs `2047 * 16` historical tokens plus one 16-token active block. The default capacity pilot therefore tests `K={1, 32, 2047}`. Vista is the default platform. Submit the pilot manually from the synchronized Vista repository with:

```bash
sbatch containers/vista_headroom_2_extension.slurm
```

The Slurm script enters the pinned Apptainer image and invokes `scripts/execute_headroom_2_extension_on_allocated_vista.sh`. That launcher refuses to run outside a Vista allocation.

After the raw directory has been synchronized to the Mac and `pilot_validation.json` reports `passed: true`, generate the required analysis with:

```bash
python benchmarking/analysis_scripts/analyze_headroom_2_extension.py \
  --run-dir experiments/results/vista/<run-id>__headroom_2_extension_pilot
```

Do not start the full sweep until the pilot runtime has been used to estimate the required Vista allocation. The full command uses `MODE=full`; by default it uses every power of two through 1024 plus the exact capacity point 2047, 10 warm-ups and 100 compute samples per regime and `K`, and 10 warm-ups plus 30 paired H2D trials per regime and `K`.

Use one workload size `N`. Each conversation has:

```text
N reusable KV blocks
N newly computed active-query blocks
```

The reusable blocks create transfer demand; the equally sized active-query portion creates the computation available to hide that transfer. `N` is fixed, not swept.

## Fixed configuration

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen2.5-7B-Instruct` |
| Representative boundary | Layer 14 entry to layer 15 attention |
| KV block size | 16 tokens |
| KV dtype | BF16 |
| One full-model KV block | 917,504 bytes (0.875 MiB) |
| One layer's slice of one KV block | 32,768 bytes (32 KiB) |
| Tensor parallelism | 1 |
| Attention backend | Exactly the backend used in Headroom Study 1 |

Lock and record the model revision, vLLM and LMCache commits, attention backend, CUDA version, GPU clocks, and power limit.

## Representative workload

Use one fixed, production-shaped prefill workload with `B=1`. Set `N` to the reusable blocks per conversation at the largest runnable turn in Headroom Study 1: normally `N=864` when `s=256`.

This gives one 27,648-token prompt: 13,824 reusable tokens followed by 13,824 newly computed active-query tokens. It fits below the fixed 32,768-token scheduler budget, so the measured interval has an exact denominator and does not depend on which requests happen to enter a batch-32 scheduler chunk. Record:

- the one conversation represented in the pass;
- active query tokens and blocks;
- reusable KV blocks per conversation;
- confirmation that newly computed blocks equal reusable blocks;
- total reusable KV blocks across the fixed workload;
- sequence lengths; and
- kernel configuration.

Do not sweep batch size, prompt shape, or `N`. They remain fixed so the study produces one computation distribution rather than a Cartesian experiment matrix. `K`, the size of the separate test DMA, is still swept independently and may exceed `N` to expose the bandwidth-saturation region.

## Part A: Maximum computation overlap per reusable KV block

### What is reusable

The historical layer-15 K and V projections already exist in the KV cache. For those reused tokens:

- do not recompute Q;
- do not recompute K;
- do not recompute V; and
- transfer only the cached layer-15 K/V slices.

The current turn's active query is separate from the reused history.

### Maximum one-layer-lookahead window

Assume the layer-15 KV transfer is issued as soon as layer 14 begins. The transfer deadline is the instant layer-15 attention needs the cached K/V.

The maximum computation window is:

```text
issue cached layer-15 K/V transfer
        |
        |-- layer-14 normalization
        |-- layer-14 Q projection for the active query
        |-- layer-14 attention
        |-- layer-14 output projection and residual
        |-- layer-14 MLP and residual
        |-- layer-15 normalization
        |-- layer-15 Q projection for the active query
        |
        `-- deadline: layer-15 attention consumes cached K/V
```

No projection in this diagram applies to reused history. Active-query work is included only because it executes before the cached-K/V deadline and can hide DMA.

### Measurement

Before timing:

1. seed the reusable prefix once and retain it through vLLM prefix caching, placing every required reusable layer-14 and layer-15 KV slice in HBM;
2. synchronize the GPU; and
3. prepare the fixed production workload.

For at least 200 repetitions:

1. record a CUDA event at layer-14 entry;
2. run the normal model computation;
3. record a CUDA event immediately before layer-15 attention consumes cached K/V; and
4. retain the complete interval.

Do not inject the additional test transfer during Part A. Require `LMCache-retrieved tokens = 0` and verify the expected vLLM HBM prefix hit on every sample. This establishes the compute window without DRAM-to-HBM retrieval before testing extra DMA traffic.

For each repetition:

```text
maximum overlap time per reusable block
    = layer-14-entry-to-layer-15-attention time
      / total reusable blocks in the fixed workload

reused-block demand rate
    = total reusable blocks in the fixed workload
      / layer-14-entry-to-layer-15-attention time
```

The first metric is the computation time available to hide transfer for each required block. The second is the minimum block-delivery rate that DMA would need to match. Both apply to the fixed `newly computed blocks = reusable blocks` workload.

Run 20 untimed warm-ups before collecting samples. Retain every sample and report count, mean, median, standard deviation, p5, and p95.

### Required distributions

#### Maximum compute-overlap time per reusable KV block

- **plot:** ECDF or histogram;
- **x-axis:** available compute-overlap time per reused layer-15 block, in microseconds;
- **y-axis:** cumulative probability or sample count.

#### Required reusable-KV delivery rate

- **plot:** ECDF or histogram;
- **x-axis:** reused layer-15 blocks required per second;
- **y-axis:** cumulative probability or sample count.

Also preserve the raw, unnormalized layer-14-entry-to-layer-15-attention interval.

## Part B: DMA during the model run

### Transfer directions

The model-active measurement is primary:

1. allocate separate test buffers in pinned Grace DRAM and HBM;
2. begin the same fixed production model workload used in Part A;
3. at layer-14 entry, issue one asynchronous copy of all `K` slices on a dedicated copy stream; and
4. measure whether it completes before layer-15 attention begins.

Run both directions:

- **H2D prefetch:** source is pinned Grace DRAM and destination is HBM.
- **D2H eviction:** source is HBM and destination is pinned Grace DRAM.

The test copy uses buffers separate from the model's valid KV. This preserves correctness while testing whether the copy **could** fit within the real dependency window.

Do not disable normal LMCache movement. Ordinary required H2D loads, D2H evictions, and other runtime data movement remain enabled and identical between the control and treatment runs. The controlled `K`-slice copy is additional traffic layered on top of that normal behavior.

Before each Part B control and treatment request, clear only vLLM's HBM prefix cache. Preserve LMCache's DRAM cache. This forces the reusable prefix through the normal LMCache path for both halves of every pair while preventing one half from inheriting an HBM hit from the other.

Also measure:

- the same normal LMCache workload without the additional `K`-slice test transfer, to establish model slowdown; and
- the same DMA transfers on an idle GPU, as a hardware reference.

`K` is the total number of slices in one DMA request, not a per-conversation count. Test H2D and D2H in separate repetitions. The study does not divide a transfer between current and future requests.

### Transfer-size sweep

Use:

```text
K = 1, 2, 4, 8, 16, 32, 64, 128,
    256, 512, 1,024, 2,048, 4,096, 8,192,
    16,384, 27,648, 32,768
```

At 32 KiB per slice, this covers 32 KiB through 1 GiB. Powers of two reveal fixed DMA overhead and the saturated-bandwidth region.

The 27,648-slice point equals 864 MiB and represents the default Headroom Study 1 maximum:

```text
32 conversations * 864 reusable blocks per conversation
```

If Headroom Study 1 uses a smaller maximum, replace 27,648 with that run's exact total.

Run 10 warm-ups and at least 30 measured repetitions per transfer size and condition. Validate copied contents outside the timed interval.

### Per-sample measurements

Record:

- `K` and bytes transferred;
- direction: H2D prefetch or D2H eviction;
- CPU enqueue time;
- CUDA-event DMA completion time;
- effective GiB/s and slices/s;
- idle or model-active condition;
- layer-14-entry and layer-15-attention timestamps;
- whether DMA met the layer-15 deadline;
- compute-window/copy-time ratio, capped at one and labeled as a timing ratio rather than measured byte-level progress;
- baseline model runtime without the additional test transfer;
- concurrent model runtime;
- absolute model-runtime increase in milliseconds;
- model slowdown percentage; and
- HBM allocation size.

Pair every model-active DMA repetition with a nearby normal LMCache control repetition using the identical workload. Calculate:

```text
absolute slowdown = concurrent runtime - control runtime

percentage slowdown = absolute slowdown / control runtime * 100
```

### Required graphs

#### DMA latency versus transferred blocks

- **x-axis:** `K`, on a log2 scale;
- **y-axis:** median DMA completion time in microseconds;
- **panels:** H2D and D2H;
- **lines within each panel:** model-active and idle-GPU reference;
- **variation:** p10-p90 band.

#### DMA bandwidth versus transferred blocks

- **x-axis:** `K`, on a log2 scale;
- **y-axis:** median effective GiB/s;
- **panels:** H2D and D2H;
- **lines within each panel:** model-active and idle-GPU reference;
- **variation:** p10-p90 band.

For each direction, mark the smallest `K` reaching at least 90% of its maximum observed model-active bandwidth. This is that direction's DMA batching knee.

#### Model interference versus transferred blocks

Use two vertically aligned panels with the same x-axis:

- **x-axis:** `K`, on a log2 scale.
- **panel A y-axis:** median raw model runtime in milliseconds.
- **panel A lines:** normal LMCache control and LMCache plus the concurrent test transfer.
- **panel B y-axis:** median model-runtime slowdown relative to control, in percent.
- **panel B line:** percentage slowdown caused by the test transfer.
- **facets:** H2D and D2H, shown separately.
- **variation:** p10-p90 band for every line.

Also report the absolute runtime increase in milliseconds for each `K` in the summary table. Do not use a dual y-axis on one panel.

## Headroom result

Use H2D results to report:

- **Typical headroom:** largest `K` meeting the layer-15 deadline in at least 50% of repetitions.
- **Conservative headroom:** largest `K` meeting the deadline in at least 95% of repetitions.

For both:

```text
transferable reusable blocks = K
required temporary HBM buffer = K * 32 KiB
```

Report the associated model slowdown. A transfer that meets the deadline by materially slowing computation is not free headroom.

Label both headroom estimates with the fixed workload size `N`.

Report the D2H latency, bandwidth knee, and model slowdown separately as eviction capacity. Do not combine D2H blocks with the H2D prefetch-headroom count.

This is one combined physical allowance. How an algorithm divides it between layer `x+1` of the current request and layer `x-1` of a future request remains out of scope.

## Procedure

1. Load the locked Qwen model and attention backend.
2. Capture and freeze one representative Headroom Study 1 prefill shape.
3. Run 20 warm-ups and 200 compute-window samples without the additional test transfer.
4. Measure the normal LMCache control workload, including its ordinary transfers and evictions but without the additional test transfer.
5. Run the model-active H2D and D2H sweeps separately, issuing each copy at layer-14 entry.
6. Run the idle-GPU H2D and D2H reference sweeps.
7. Validate transfers and save every raw sample.
8. Write the headroom and invariant summaries on the GPU node.
9. Synchronize the complete run directory locally, verify it, and generate the two computation distributions and three DMA/interference graphs on the local host.

## Cheap pilot required before the full job

### Purpose

The pilot checks that:

1. layer-boundary instrumentation, DMA timing, interference measurement, serialization, synchronization, and plotting all work end to end; and
2. the smallest and largest planned measurements are feasible on Vista.

It is not used for the final headroom conclusion.

### Pilot workload

Use the locked Qwen configuration and one conversation with:

```text
N = 32 reusable blocks
N = 32 newly computed active-query blocks
```

Run:

- 5 warm-up compute-window samples;
- 20 measured compute-window samples; and
- 5 measured DMA repetitions per direction, activity condition, and pilot `K`.

Use four DMA sizes:

| `K` | Bytes | Purpose |
| ---: | ---: | --- |
| 1 | 32 KiB | fixed-overhead endpoint |
| 32 | 1 MiB | small batched copy |
| 1,024 | 32 MiB | middle-of-range copy |
| 32,768 | 1 GiB | allocation and maximum-size feasibility |

For each `K`, test H2D and D2H independently under both model-active and idle-GPU conditions. Capture one short profiler trace for the model-active `K=1,024` condition in each direction to verify stream overlap.

Target at most 15 GPU minutes after the model is loaded. Stop at 25 minutes and diagnose rather than expanding the pilot.

### Pilot invariants

The GPU job must write a machine-readable `pilot_validation.json` containing every check, observed value, tolerance, and pass/fail result.

The pilot passes only if:

- newly computed blocks equal reusable blocks;
- the fixed workload shape is identical across repetitions;
- layer-14 entry precedes layer-15 attention in every sample;
- the measured overlap window is positive;
- Part A contains no additional controlled DMA transfer;
- normal LMCache traffic remains enabled in model-active Part B;
- each test copy begins at layer-14 entry;
- profiler traces show actual model/copy overlap for the selected trace conditions;
- H2D and D2H sources and destinations are correct;
- transferred bytes equal `K * 32 KiB`;
- transfer-content validation passes;
- the 1 GiB source and destination buffers allocate successfully;
- DMA and model timestamps are monotonic;
- raw control and treatment model runtimes are both retained;
- absolute and percentage slowdowns recompute exactly from paired raw rows;
- latency, bandwidth, deadline-hit, and buffer-size summaries recompute from raw rows; and
- all expected raw samples, summaries, logs, traces, and counters are present.

Increasing `K` should increase transferred bytes and usually increases copy latency, but do not fail solely because noisy latency medians are not perfectly monotonic.

A missed layer-15 deadline, low bandwidth, or measurable model slowdown is a valid scientific result—not a pilot failure. The pilot fails only when the measurement is incorrect, incomplete, or infeasible.

### Pilot stop rule

Do not launch the full Headroom 2 sweep until the pilot passes and every pilot graph can be regenerated from the synchronized local raw data.

## Validity checks

Rerun if:

- workload shape changes between samples;
- projection work is attributed to reused history;
- reused KV is absent from HBM during the Part A baseline;
- the additional test transfer runs during the Part A compute-window measurement;
- normal LMCache movement or eviction is disabled in Part B;
- DMA and model execution do not overlap in the model-active condition;
- the model-active copy is issued after layer-14 entry;
- the H2D source is not pinned Grace DRAM or its destination is not HBM;
- the D2H source is not HBM or its destination is not pinned Grace DRAM;
- transfer validation fails; or
- model, backend, CUDA configuration, clocks, or power limit changes.

## Outputs

```text
run_manifest.json
raw/compute_window.jsonl
raw/dma.jsonl
raw/scheduler_barrier.jsonl
summary.json
pilot_validation.json
traces/model_active_h2d_k1024.nsys-rep    # pilot
traces/model_active_d2h_k1024.nsys-rep    # pilot
artifact_inventory.json
SHA256SUMS
analysis/dma_summary.csv
analysis/analysis_summary.json
analysis/compute_overlap_per_reused_block_ecdf.png
analysis/required_block_delivery_rate_ecdf.png
analysis/dma_latency_vs_blocks.png
analysis/dma_bandwidth_vs_blocks.png
analysis/model_interference_vs_blocks.png
```

## GPU-node and local-host responsibility

Use the GPU node only for measurements and the minimum derived statistics needed to prove invariants.

The GPU job must produce:

- the run manifest and resolved configuration;
- all raw compute-window, DMA, and paired control/treatment samples;
- timing, transfer-validation, memory, and interference counters;
- logs and profiler traces;
- the GPU summary and validation files; and
- `artifact_inventory.json` and `SHA256SUMS` covering every GPU-produced artifact.

Do not generate final graphs on the GPU node.

Synchronize the complete run directory to the local host under:

```text
experiments/results/<run_id>__headroom_2_<pilot-or-full>/
```

After synchronization, verify checksums and expected row counts locally. Generate every graph on the local host from the synchronized raw data. Store the graph files inside that same local run directory.

The local run directory is the authoritative copy and must contain all raw data, derived summaries, logs, traces, validation results, checksums, plotting inputs, and graphs. The run is incomplete until this local copy passes verification. Do not delete GPU-node staging data before local verification succeeds.

## Implementation

- GPU measurement: `benchmarking/runners/run_headroom_2.py`
- layer/DMA instrumentation: `benchmarking/headroom_studies/headroom_2_probe.py`
- local validation and plotting: `benchmarking/analysis_scripts/analyze_headroom_2.py`
- manual Vista execution: `scripts/execute_headroom_studies_on_allocated_vista.sh`
- local pull and plotting: `scripts/pull_and_analyze_headroom_results.sh`
- operator instructions: `docs/headroom_studies_vista_execution.md`
