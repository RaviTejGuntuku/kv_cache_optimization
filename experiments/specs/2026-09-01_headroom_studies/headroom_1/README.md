# Headroom Study 1: Prefill versus Decode

- **Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Hardware:** one 96 GiB Vista GPU
- **GPU-job budget:** 3.5-5 hours
- **Runtime:** LMCache, plus an HBM-resident oracle for prefill only

## Question

This study asks:

1. how long the GPU spends processing each batch's prefill compared with its decode; and
2. how much prefill time LMCache could recover if every reusable KV block were already in HBM.

The second quantity is the prefetch headroom:

```text
prefetch headroom = LMCache prefill time - HBM-oracle prefill time
```

If prefill is a small part of the batch or LMCache is already close to the oracle under high memory pressure, future-request prefetching is unlikely to be worthwhile.

## What batch size means

Batch size `B` means that `B` independent conversations are submitted together. For example, the batch-4 run contains four different conversations following the same length schedule.

The conversations must not share prefixes or KV blocks. Give them different first token blocks and different cache keys. Reuse occurs only between successive turns of the **same** conversation.

Each batch size is a separate experiment:

```text
B=1 run ends -> clear caches and restart -> B=4 run begins -> ...
```

Never grow one live batch into another batch size.

### What changes when B is greater than 1?

With `B=1`, one request enters, finishes prefill, and then decodes.

With `B>1`, the requests are released together, but vLLM may:

- admit them at slightly different moments; and
- split their prefills into several prefill-only chunks.

This study still treats all `B` requests as one cohort. The required execution order is:

```text
prefill all B requests
        ↓
wait until the last prefill finishes
        ↓
decode all B requests completely
        ↓
submit the next turn
```

No iterative decode kernel may run while any request in the cohort still has unfinished prefill. Chunked prefill is allowed; prefill/decode mixing is not.

## Multi-turn workload

The node must alternate exactly:

```text
Turn 1 prefill -> Turn 1 decode -> Turn 2 prefill -> Turn 2 decode -> ...
```

Within one conversation, every new request contains the complete previous request's prompt **and** generated response as an exact prefix.

Use `s = 256` tokens:

| Turn | New input | Forced output | Reusable prefix at arrival | Prompt entering prefill | Reusable blocks per conversation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 256 | 256 | 0 | 256 | 0 |
| 2 | 512 | 512 | 512 | 1,024 | 32 |
| 3 | 1,536 | 1,536 | 1,536 | 3,072 | 96 |
| 4 | 4,608 | 4,608 | 4,608 | 9,216 | 288 |
| 5 | 13,824 | 13,824 | 13,824 | 27,648 | 864 |

Each turn's forced output length equals its new input length. Ignore EOS. Generate exactly the requested number of output tokens.

Generate exact token sequences, not strings assumed to have a certain token count. Within a batch, the conversations use different token sequences. LMCache and oracle must replay the same conversations token-for-token, in the same order, with the same seed. Greedy outputs must also match.

## Why five turns stress 96 GiB

For this Qwen model, one token's full-model KV state occupies:

```text
2 (K and V) * 28 layers * 4 KV heads * 128 dimensions * 2 bytes
= 57,344 bytes/token
= 56 KiB/token
```

After Turn 5, each conversation contains 41,472 tokens. Because the 32 conversations share no blocks:

```text
41,472 tokens * 32 conversations * 56 KiB = 70.88 GiB of KV
```

The BF16 weights add roughly 14-15 GiB, leaving about 10 GiB for activations and runtime workspaces. Turn 6 would require 212.62 GiB of KV alone at batch 32 and cannot fit.

Before the full job, test batch-32 Turn 5 once. If it does not fit, lower `s` to the largest multiple of 16 that does fit. Use that same `s` for every LMCache and oracle run, and regenerate the workload table and graph x-values.

## Conditions

### LMCache

Benchmark LMCache normally:

- use exact-prefix reuse;
- do not force blocks into HBM or DRAM;
- allow LMCache and vLLM to retain, move, or evict blocks normally; and
- record how many reusable blocks came from HBM and DRAM on every turn.

The measured prefill includes normal lookup, retrieval, transfer, and computation.

### HBM-resident prefill oracle

The oracle changes only prefill:

- keep every conversation's previous prompt-and-response KV blocks in HBM after decode;
- verify that all reusable blocks are in HBM before starting the next prefill timer;
- exclude any setup needed to establish that residency from the timer; and
- count the oracle's blocks against the same 96 GiB capacity.

The oracle computes only the newly appended input. It still generates the same forced response to construct the next turn, but there is no separate “decode oracle” and oracle decode results are not graphed.

Turn 1 has no reusable KV, so LMCache and oracle should have nearly identical Turn-1 prefill measurements.

## Timing B greater than 1

Record timestamps for every request, but use cohort boundaries for the headline graphs.

```text
common client release
        ↓
first cohort request admitted
        ↓
requests may finish prefill at different times
        ↓
last cohort request finishes prefill  ← batch prefill ends
        ↓
cohort decode
        ↓
last cohort request finishes decode   ← batch decode ends
```

Definitions:

- **Batch release:** the common client-side timestamp at which all `B` requests are released concurrently.
- **Batch admission:** the earliest scheduler-admission timestamp among the `B` requests. Later per-request admissions are also recorded.
- **Prefill barrier:** the time when the last request in the cohort finishes prefill and all first tokens are ready.
- **End-to-end prefill makespan:** batch release to prefill barrier.
- **Engine-side prefill makespan:** earliest batch admission to prefill barrier.
- **Whole-batch decode time:** prefill barrier to completion of the last request's forced decode.
- **Per-request prefill latency:** that request's own submission to its own first-token-ready time.

### Concrete B=4 example

Suppose four requests are released at 0 ms. vLLM first admits cohort work at 2 ms. Their prefills finish at 80, 85, 91, and 95 ms.

- End-to-end prefill makespan is 95 ms.
- Engine-side prefill makespan is 93 ms: `95 - 2`.
- Mean per-request prefill latency is the mean of 80, 85, 91, and 95 ms.
- Decode cannot begin until the 95 ms prefill barrier.

The makespan is the primary metric because it determines when the node can switch from prefill to decode. Also report mean and p95 per-request prefill latency in the summary so user-visible latency is not lost.

## Fixed configuration

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen2.5-7B-Instruct` |
| KV block size | 16 tokens |
| KV dtype | BF16 |
| Tensor parallelism | 1 |
| Scheduler | FIFO with the cohort barrier above |
| Batch sizes | 1, 4, 8, 16, 32 |
| Sampling | Greedy with a fixed seed |
| Output termination | Ignore EOS and force the specified length |
| Repetitions | 3 complete five-turn runs after warm-up |

Lock and record the model and tokenizer revisions, vLLM and LMCache commits, attention backend, CUDA version, GPU clocks, and memory limit.

## Procedure

For each batch size `B`:

1. Generate `B` disjoint conversations once.
2. Run both conditions with those exact conversations.
3. Before each condition, start a fresh server with empty LMCache and vLLM caches.
4. Run one untimed five-turn warm-up, then clear the caches.
5. Run three measured five-turn repetitions, clearing caches between repetitions.
6. For every turn, release all `B` requests together.
7. Enforce the all-prefill barrier, then finish the cohort's forced decode.
8. Append each response only to its corresponding conversation.
9. Write raw timestamps and counters after every repetition.
10. Stop the server before testing another batch size or condition.

Record per-request submission, admission, prefill-completion, first-token, and request-completion timestamps. Also record lookup time, H2D transfer time, prompt tokens, reusable blocks, HBM-hit blocks, DRAM-hit blocks, achieved batch size, and peak HBM use.

## Required graphs

Produce two figures.

### Figure 1: Prefill makespan versus reusable KV blocks

- **x-axis:** reusable KV blocks in each conversation: `0, 32, 96, 288, 864`.
- **panel A y-axis:** median end-to-end batch prefill makespan in milliseconds.
- **panel B y-axis:** median engine-side batch prefill makespan in milliseconds.
- **lines:** one line per `(condition, batch size)`.
- **encoding:** color is batch size; solid is LMCache; dashed is the HBM oracle.
- **variation:** min-max whiskers across the three repetitions.

Connect points only within the same condition and batch size. Batch-size series are separate even though they share the same per-conversation x-values. Keep both panels' axes and styling identical.

The `x=0` Turn-1 point is the no-reuse sanity check.

### Figure 2: Decode time versus reusable KV blocks

- **x-axis:** the same reusable blocks per conversation.
- **y-axis:** median whole-batch decode time in milliseconds.
- **lines:** one LMCache line per batch size.
- **encoding:** color is batch size.
- **variation:** min-max whiskers across the three repetitions.

There is no decode oracle. For decode, the x-value identifies the conversation state at the start of the turn; the workload table gives its prompt and forced-output lengths.

## Decision rule

For every point, report:

```text
prefill share = LMCache prefill makespan
                / (LMCache prefill makespan + LMCache decode time)

oracle headroom = LMCache prefill makespan - oracle prefill makespan
```

Report oracle headroom in milliseconds and as a percentage of LMCache prefill makespan.

The project has little demonstrated headroom if, at batch 16 and 32 on the largest runnable turn, LMCache is within 5% of the oracle or their difference is no larger than run-to-run variation.

Further prefetch work is supported only if prefill consumes a material share of the batch and LMCache remains consistently slower than the oracle.

## Cheap pilot required before the full job

### Purpose

The pilot validates:

1. the complete request, measurement, serialization, synchronization, and plotting flow; and
2. that the intended measurements and invariants are achievable on Vista.

It is not used for the final headroom conclusion.

### Pilot workload

Use the locked Qwen configuration with:

| Field | Pilot value |
| --- | --- |
| Batch sizes | 1 and 4 |
| Base unit | `s = 64` tokens |
| Turns | 1-3 only |
| Measured repetitions | 5 per condition after one warm-up |
| Conditions | normal LMCache and HBM-resident prefill oracle |

This preserves the same conversation growth rule and exact `prefill -> decode` alternation while keeping generation cheap.

Target at most 20 GPU minutes after the model is loaded. Stop at 30 minutes and diagnose rather than allowing the pilot to turn into a partial full run.

Also run one untimed batch-32 capacity probe for the intended full Turn-5 shape:

1. load the model and production runtime;
2. allocate the intended 70.88 GiB KV footprint without block sharing;
3. reserve the runtime workspace needed by the production configuration;
4. execute one representative final-turn prefill chunk and one decode step; and
5. verify that batch 32, cache counters, and cohort-barrier instrumentation work without OOM.

This probe does not replace the full conversation run. It only prevents spending the full job discovering that the intended allocation or instrumentation cannot run.

### Pilot invariants

The GPU job must write a machine-readable `pilot_validation.json` containing each check, observed value, tolerance, and pass/fail result.

The pilot passes only if:

- every request has the exact specified input and forced-output length;
- each turn reuses the complete previous prompt and response;
- conversations within a batch share zero prefix blocks;
- LMCache and oracle replay identical tokens and outputs;
- stage timestamps are monotonic and reproduce the recorded durations;
- no decode kernel runs before the cohort prefill barrier;
- the oracle reports every reusable block in HBM before timing;
- oracle preload work is absent from the timed interval;
- LMCache uses its normal placement policy;
- Turn 1 LMCache and oracle prefill makespans agree within measurement noise;
- on reuse turns, oracle median prefill makespan is no slower than LMCache beyond the noise guard;
- all expected raw rows, summaries, logs, and counters are present; and
- the batch-32 capacity probe completes without OOM.

Use this pilot noise guard:

```text
allowed oracle regression
    = max(1 millisecond, 5% of paired LMCache median prefill makespan)
```

For each reuse turn, compute the paired difference:

```text
LMCache prefill makespan - oracle prefill makespan
```

Fail the pilot if its median is more negative than the noise guard. Individual samples may reorder because of noise; the invariant is that the oracle cannot be **materially** slower when its transfer time is excluded.

Recompute every reported median, min, max, percentage, and headroom value from the raw pilot rows and assert equality within floating-point tolerance.

### Pilot stop rule

Do not launch the full Headroom 1 job until all pilot checks pass and the pilot graphs can be regenerated from the synchronized local data. A scientific result such as a very small oracle gap is not a pilot failure; an invalid measurement or broken data flow is.

## Validity checks

Rerun a condition if:

- conversations within a batch share any prefix block;
- LMCache and oracle receive different tokens, conversation ordering, or outputs;
- token lengths or within-conversation prefix reuse are wrong;
- EOS ends a response early;
- LMCache placement was manually forced;
- any iterative decode runs before the entire cohort finishes prefill;
- the oracle starts timing before all reusable blocks are in HBM;
- model, backend, block size, or memory limit differs between conditions; or
- the achieved batch size differs from `B`.

If batch-32 Turn 5 does not fit after the pre-job adjustment, report the largest common completed turn rather than comparing different workloads.

## Outputs

```text
<condition>_b<batch>/run_manifest.json
<condition>_b<batch>/raw/cohorts.jsonl
<condition>_b<batch>/raw/requests.jsonl
<condition>_b<batch>/raw/scheduler_barrier.jsonl
<condition>_b<batch>/summary.json
<condition>_b<batch>/pilot_validation.json
capacity_probe/capacity_probe.json
artifact_inventory.json
SHA256SUMS
analysis/headroom_1_summary.csv
analysis/pilot_validation.json
analysis/prefill_makespan_vs_reusable_blocks.png
analysis/decode_time_vs_reusable_blocks.png
```

## GPU-node and local-host responsibility

Use the GPU node only for measurements and the minimum derived statistics needed to prove invariants.

The GPU job must produce:

- the run manifest and resolved configuration;
- all raw per-request and per-batch samples;
- cache, timing, memory, and correctness counters;
- the scheduler-barrier log;
- per-condition summaries and validation; and
- `artifact_inventory.json` and `SHA256SUMS` covering every GPU-produced artifact.

Do not generate final graphs on the GPU node.

Synchronize the complete run directory to the local host under:

```text
experiments/results/<run_id>__headroom_1_<pilot-or-full>/
```

After synchronization, verify checksums and expected row counts locally. Generate every graph on the local host from the synchronized raw data. Store the graph files inside that same local run directory.

The local run directory is the authoritative copy and must contain all raw data, derived summaries, logs, traces, validation results, checksums, plotting inputs, and graphs. The run is incomplete until this local copy passes verification. Do not delete GPU-node staging data before local verification succeeds.

## Implementation

- GPU measurement: `benchmarking/runners/run_headroom_1.py`
- production capacity probe: `benchmarking/runners/probe_headroom_1_capacity.py`
- local validation and plotting: `benchmarking/analysis_scripts/analyze_headroom_1.py`
- manual Vista execution: `scripts/execute_headroom_studies_on_allocated_vista.sh`
- local pull and plotting: `scripts/pull_and_analyze_headroom_results.sh`
- operator instructions: `docs/headroom_studies_vista_execution.md`
