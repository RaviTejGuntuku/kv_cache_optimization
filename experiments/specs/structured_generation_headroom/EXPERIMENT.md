# Structured generation headroom: study plan and completed results

## Latest completed study: National Compute MI355X — November 12, 2026

The authorized study completed on **eight AMD MI355X GPUs (288 GiB each)** at `160.211.36.75`, using the separate ROCm copy; original Vista/RunPod runners are unchanged. **44 schemas × four models × three modes = 528 primary attempts**, one pass, reasoning on, unconstrained/XGrammar/strict llguidance; no LMQL, filler, repair or warm repeat. Eight-device smoke checks passed. The **42-cell pilot finished, was pulled to the Mac, and passed independent score and timing verification**, with zero runtime failures. Verified pilot: `experiments/results/20261112T202638Z__structured_generation_headroom_pilot`.

Full run: `20261112T203524Z__structured_generation_headroom_full`, **528/528 completed and independently verified on the Mac at 21:17 UTC** (3:17 PM Central). The full measured run took **41.8 minutes**, following the successful pilot. All checks passed: exact grid/conditions, original-schema score recomputation, budgets, reasoning-before-final, artifact inventories and GPU timing accounting. **Zero runtime failures**.

| Mode | Schema-valid outputs / 176 assigned | Completed but schema-invalid | Compiler rejections | Incomplete final / reasoning |
| --- | ---: | ---: | ---: | ---: |
| Unconstrained | 122 (69.3%) | 40 | 0 | 1 / 5 |
| XGrammar | 138 (78.4%) | 10 | 0 | 23 / 5 |
| llguidance | 109 (61.9%) | 0 | 48 | 15 / 4 |

Unconstrained also produced eight invalid-JSON outputs. llguidance rejected the same 12 of 44 schemas for each model; this is a coverage limitation, separate from output correctness. All 109 completed llguidance outputs were schema-valid. Incomplete generations and rejections remain in the assigned-case denominator. These are suite-level results, not a population-wide estimate.

[Results website](http://127.0.0.1:8771/?v=44#study=20261112T203524Z__structured_generation_headroom_full) · [per-model stress/control plot](../../results/20261112T203524Z__structured_generation_headroom_full/analysis/cohort_performance.png) · [per-attempt stage timings](../../results/20261112T203524Z__structured_generation_headroom_full/analysis/stage_timings.csv) · [error taxonomy](../../results/20261112T203524Z__structured_generation_headroom_full/analysis/error_taxonomy.json).

Controller workflow: Mac controller `scripts/control_headroom44_nationalcompute.py` backs up immutable records every 30 seconds, verifies worker inventories, merges completed cohorts, independently recomputes scores/timing checks and generates the website artifacts on the Mac. The results website discovers the verified cohort automatically. The [National Compute runbook](NATIONAL_COMPUTE.md) records the exact image, platform checks, directories, failure/recovery history and execution status.

The lease expires **November 13 at 00:01 UTC**; compute cutoff is **November 12 at 23:31 UTC**, leaving 30 minutes for retrieval. The user explicitly approved this node's image build without publication. Agents must not release, reboot or shut down the machine. The earlier TACC first batch started during preparation; its automatic follow-on submission controller was stopped to prevent duplicate allocations. Its running batch and raw data were preserved separately. No new RunPod session was started.

## Analysis of the November 12 MI355X run

Counts below are valid completed outputs out of **44 assigned schemas per model/mode**, not conditional-on-compiler-acceptance rates.

| Model | Unconstrained | XGrammar | llguidance |
| --- | ---: | ---: | ---: |
| Qwen3-8B | 32/44 | 31/44 | 26/44 |
| Qwen3-14B | 39/44 | 34/44 | 26/44 |
| Mistral-7B | 14/44 | 34/44 | 27/44 |
| Mistral-Small-24B | 37/44 | 39/44 | 30/44 |

XGrammar helps Mistral-7B strongly, but Qwen3-14B drops from 39 to 34 valid outputs: schema errors fall from four to two, while seven final outputs now exhaust the budget (versus none unconstrained). This is a completion problem, not an increase in completed schema violations.

llguidance accepts 32/44 schemas for each model: 109 of 128 accepted requests produce valid outputs; the other 19 run out of final/reasoning budget. None of its completed outputs violate the schema. Its 12 unique rejections comprise four exact-oneOf cases, three uniqueItems cases, three if/then cases, one propertyNames case, and one unresolved-reference case. The reference case is a packaging/registry issue; do not count it as an intrinsic expressiveness limit.

**Concrete failure evidence:**

- Mistral-Small-24B with XGrammar omits required `decorations[0].opacity` in stress-44 (`3a8e2ad6c3ce09517c0fa5ca`); compiler warnings flag incomplete allOf support.
- Qwen3-8B with XGrammar emits a JSON string instead of an object in control-19 (`b7a3a94f3ccefc7f38591508`), with no compiler warnings. CPU replay of the saved output through the upstream parser accepts both the output and EOS. A minimal schema with root type/required plus required-only anyOf branches also accepts the invalid root string `"hello"`. This reproduces a schema-conversion gap without GPU masking.
- All 23 XGrammar and 15 llguidance incomplete-final outputs reached the 4,096-token budget and remain unparseable JSON under the study profile. Fifteen XGrammar and nine llguidance cases have at least 256 trailing whitespace characters. Some others keep extending strings/arrays or repeating fields.
- A simple shape-control case loops on whitespace in both decoders. Mistral-7B example: XGrammar `aa124ceef39059fd4436d5aa`, llguidance `30511d5a15fc8e50e4a3eeb2`.

**Important baseline qualification:** installed XGrammar already provides `max_whitespace_cnt`; this run left it unset. CPU replay accepts the saved whitespace loop under defaults, rejects EOS because the object is unfinished, and rejects that looping prefix when the existing cap is set to one. This does **not** establish that a cap makes actual model generation succeed; that needs a controlled first-pass rerun. Do not label whitespace prevention itself a novel research gap. Likewise, one of the ten XGrammar schema errors is stress-30's format-only oneOf under the explicit formats-off profile; it is weaker real-world evidence than missing fields/wrong root types.

**Performance:** ratios below compare mean end-to-end request latency against unconstrained generation on the exact same model/schema pairs. XGrammar uses all 44 pairs; llguidance uses its 32 accepted schemas. They include changed generation length and budget exhaustion, not just mask application overhead.

| Model | XGrammar vs unconstrained | llguidance vs unconstrained |
| --- | ---: | ---: |
| Qwen3-8B | +55% | +35% |
| Qwen3-14B | +54% | +54% |
| Mistral-7B | +14% | +19% |
| Mistral-Small-24B | +23% | +33% |

Median paired latency changes are approximately -1.5% to +1.8%; mean costs are worse because a minority of requests become much longer. Qwen final-token work grows roughly 3x under the decoders. On the common 32-schema subset, median backend setup/compilation plus matcher initialization is about 25–118 ms for XGrammar versus about 1 ms for llguidance, using shared tokenizer metadata. These are the configured single-pass AMD measurements, **not** full service cold start or isolated mask-kernel benchmarks. End-to-end tail cost and producing a finished valid object are more immediate issues than median setup time in this run.

Machine-readable analysis and CPU diagnostic outcomes: `experiments/results/20261112T203524Z__structured_generation_headroom_full/analysis/headroom_review.json`. Recommended next check, before claiming new completion research: repeat the whitespace-loop cases as fresh first-pass tests using existing whitespace controls, with the same model, prompt, sampling and budgets. Separately retain schema-faithfulness cases (allOf interactions, pattern plus length, root anyOf plus sibling constraints) as regression targets. No new GPU run was launched for this analysis.

## Earlier TACC / RunPod continuation (historical)

Revised 2026-11-10: **three modes, one measured pass, no LMQL and no separate warm timing pass**. This section supersedes the earlier three-mode configuration **for the proposed next cohort only**. The completed results below remain unchanged. The user subsequently authorized implementation and TACC submission. Pilot **1135934** was submitted at **7:52 p.m. Central on November 10**: one GH node, gh-dev, 60 minutes, 8 CPU cores. At submission the scheduler estimated **midnight November 11 Central**; this is not a reservation. Full submission remains gated on independently verified Mac pilot results and timing checks.

### Five-p.m. deadline request — November 12, about 1:05 p.m. Central

The user requested a RunPod switch and results by **5 p.m. Central today**. At the live queue check, TACC full job 1139708 remained **PENDING / Priority**, and Slurm's start estimate had moved to **9 p.m. Central**, so this path cannot satisfy the stated deadline. The RunPod A100 pod remains stopped; its old session authorization has expired and is not silently renewed.

The experiment remains **44 schemas (24 stress + 20 easier) × four models × three modes × one pass = 528 primary attempts**. Models: Qwen3-8B, Qwen3-14B, Mistral-7B-Instruct-v0.3, Mistral-Small-24B-Instruct-2501, using the existing immutable revisions. Modes: unconstrained final generation, XGrammar, strict llguidance. Reasoning on in all modes, unconstrained until final generation; same prompts, BF16/SDPA, 4,096 reasoning and 4,096 final tokens, single internal seed, eight CPU threads per GPU, no warm pass, no retry/repair, no LMQL or custom filler. Original-schema independent scoring, parser coverage and detailed timing stages remain required. The corrected download plan requires 107.56 GB rather than the failed wildcard's 169.20 GB.

Live capacity query: two H100 SXMs listed at **$5.38/hour combined**, but no four-H100 or two/four-A100 host. Four B200s were listed at **$23.92/hour combined** on Community Cloud. These are inventory indications, not reservations; actual creation and runtime must confirm availability, rate and pinned CUDA compatibility.

**Proposed deadline-oriented session, pending approval:** one four-B200 pod; estimate **2–3 hours including setup/pilot/analysis**; maximum **three GPU-hours of wall time or 5 p.m. Central, whichever comes first**, hence at most **$71.76 GPU cost plus storage** at the quoted rate. Use a new on-platform smoke/pilot before 528 main attempts, verify on Mac, and stop if runtime compatibility or the completion forecast fails. Do not truncate budgets, skip difficult tasks, weaken schemas or select retries to claim meeting the deadline. Until the pilot is measured, 5 p.m. completion is a target, not a guarantee. The cheaper two-H100 option is estimated at 3–4 hours, giving appreciably less deadline margin.

The RunPod runner/controller now accept a uniform two- or four-GPU configuration with a declared GPU family and hourly cap; each GPU receives eight CPU cores and complete model/schema/mode blocks. This is preparation only: no new pod is created until approval of the specific session. If RunPod is provisioned successfully, cancel the pending TACC cohort/controller to avoid duplicate full-study execution, retaining its verified pilot. Retain the lifecycle guard, explicit session stop time, source/input hashes and independent Mac verification.

### TACC full launch — November 12, 12:54 p.m. Central

The user requested TACC execution and renewed authentication. The completed original pilot was recovered by checksummed transfer into its existing partial Mac directory, then verified against its complete sealed remote inventory. **All 42/42 raw records are present**, scores recompute, budgets and reasoning boundaries pass, and GPU timing-event counts/durations pass. Outcomes: **28 valid, 5 schema errors, 3 JSON errors, 3 final-budget incompletes, 3 unsupported inputs**. These are successful measurement checks, not a claim that every generated answer conformed. [Verified pilot](http://127.0.0.1:8771/?v=44#study=20261111T032901Z__structured_generation_headroom_pilot).

The live Vista inference source and all representations still exactly match the pilot's frozen hashes. **Keep that measured remote implementation unchanged**; do not sync the newer RunPod/download or generic-mask-warmup changes over it. The full Vista run reuses the existing pinned container and cached model files, so the RunPod download failure is not on this path. Pilot/full compatibility is checked against actual measured manifests, not the latest Mac working-tree source.

Pilot-derived projections for eight logical workers are approximately **4,642–5,476 seconds per shard**, including the controller's loading allowance and 25% request-time margin. Four shards would exceed the dev limit (~9,818 seconds each). The full study therefore uses **four sequential allocations**, each **2 GH nodes, gh-dev, 8 CPU threads/request, at most 2 hours**, with disjoint worker offsets 0/2/4/6 out of 8 logical workers. It is still **528 unique attempts total** and at most two measured GPUs at once. Expected execution across the four waves is about **5–6 hours**, excluding queue waits; the allocation maximum is 8 hours. This replaces the earlier two-batch projection, using measured pilot evidence.

**First full job: `1139708`**, submitted at approximately **12:54 p.m. Central**. Full run ID: `20261112T185419Z__structured_generation_headroom_full`. Initial state: **PENDING / Priority**. At 12:55 p.m. Central, Slurm estimated a first-batch start at **3:00 p.m. Central on November 12**; this is not a reservation and may change. The Mac controller, running under `caffeinate`, submits each later batch only after the previous succeeds, checks frozen inputs before each submission, and retrieves/verifies/analyses the final 528-record union. Controller log: `/tmp/headroom44-vista-full-controller.log`; ledger: `experiments/results/20261112T185416Z__headroom44_vista_pipeline.jsonl`. No failed model output is retried or repaired. The original pilot remains separate from main accuracy/timing results.

RunPod `mz3f56gk2oj28d` remains **stopped/EXITED** after its setup failure. This TACC authorization does not restart it or renew its expired GPU billing session; the outstanding RunPod restart request is superseded by the user's platform switch. Cached remote pod disks may still incur storage charges.

### Latest status — RunPod stopped after download failure

The RunPod setup failed at **12:48:36 a.m. Central, November 12**, before any pilot or full-study generation. The controller stopped pod `mz3f56gk2oj28d` at **12:48:39 a.m.**; the live API/guard subsequently reports **EXITED**. **0/42 pilot and 0/528 main attempts ran.** Approximately 12 minutes at $2.78/hour implies about **$0.56 GPU cost**, plus storage; this is an estimate, not an invoice.

Root cause: our broad `*.safetensors` download pattern fetched both Transformers' indexed shards and Mistral's redundant consolidated checkpoints. The pinned repository inventories total **169.20 GB** under that wildcard, versus **107.56 GB** actually required by Transformers, exceeding the selected 150 GB volume. Mistral-7B contributes 14.50 GB and Mistral-Small-24B 47.14 GB of redundant consolidated weights. This was a setup error in our download selection, not a model/schema/decoder failure.

The prepared fix reads each pinned `model.safetensors.index.json`, downloads only referenced weight shards plus root tokenizer/configuration files, removes only the exact unnecessary consolidated-weight blobs/partials in the study's model cache, and requires remaining-download bytes plus a 20 GiB disk reserve before proceeding. Explicit cache location, selection regression tests and source hashes are retained. No GPU restart or new billed session has been authorized or performed by this status check. The original seven-hour session expires at 7:36:37 a.m.; do not silently reset or extend it for another attempt. Remote disks are retained after the failure stop for recovery; GPU compute billing is stopped, while storage can still bill.

### Active RunPod session — November 12, 12:36 a.m. Central

The user instructed “start.” The proposed PCIe capacity had disappeared before allocation; the original explicitly approved **two A100 SXM 80GB** configuration then became available at a lower Community Cloud rate. After reducing storage to fit the host, the maintained lifecycle tool created **pod `mz3f56gk2oj28d` at 06:36:37 UTC / 12:36:37 a.m. Central on November 12**. The live Pod API reports **two GPUs and $2.78/hour combined**, below the original approved $3.58/hour rate. The seven-hour deadline is **13:36:37 UTC / 7:36:37 a.m. Central**, maximum GPU cost **$19.46 plus storage**, below the original $25.06 GPU authorization. No other pod was successfully created by the preceding failed requests.

Actual hardware is **two NVIDIA A100-SXM4-80GB devices, 81,920 MiB each** on one host. Runtime checks passed with Torch `2.8.0.dev20250319+cu128`, CUDA 12.8, Transformers 4.57.1, XGrammar 0.2.8, llguidance 1.9.1 and jsonschema 4.25.1. Persistent storage is 150 GB, container disk 30 GB. The four public pinned models are downloading; GPU generation has not yet been reported as started. An unscored, unrelated grammar initializes schema-independent mask kernels outside measured requests.

The controller runs on the Mac under `caffeinate`: `benchmarking.grammar_headroom.runpod_headroom44_pipeline`; its live diagnostic log is `/tmp/headroom44-runpod-controller.log`, with an append-only ledger under `experiments/results/*__headroom44_runpod_pipeline.jsonl`. It performs setup → 42-case pilot → sealed retrieval and independent Mac scoring/timing checks → forecast gate → 528-case full run → sealed retrieval/analysis → guard-managed stop. Source/representation hashes are checked before full advancement. No LMQL, warm pass, repeated-seed sweep, or accuracy repair is included. The idle guard remains enabled (five-minute checks, 30-minute idle stop, session deadline); separate agent permission to disable it was neither requested nor granted.

This RunPod cohort is separate from the incomplete local copy of the completed Vista pilot; its raw measurements are never mixed with the Vista or prior H100/H200 cohorts. Pending historical approval questions about alternative hardware do not authorize additional simultaneous sessions.

### RunPod fallback — approved A100 session, capacity blocked

On November 11 the user selected RunPod and approved **2 × A100 SXM 80GB, at up to $3.58/hour combined, with a seven-hour hard limit ($25.06 GPU maximum, plus storage)**. The lifecycle guard remains enabled, including the 30-minute idle stop and the session deadline. No permission was given to disable it.

The single-pass runner now supports a guarded RunPod session; `execute_headroom44_runpod.sh` sets up the pinned environment, downloads all four pinned models, and gives each GPU worker 8 CPU cores. `runpod_headroom44_pipeline.py` performs setup → 42-case pilot → verified Mac retrieval/scoring/timing checks → forecast gate → 528-case full run → verified Mac analysis → guard-managed stop. Measured raw data stays on the GPU host until retrieval. The existing 17 received TACC pilot records independently pass their timing-event and scoring checks but are not treated as a complete TACC pilot.

RunPod's live API confirmed A100 SXM prices ($1.79/GPU-hour Secure; $1.39 Community), but creation requests for a two-SXM host returned **no instances available** on both clouds. A smaller CPU-memory/disk request also failed. **No pod was created; no GPU billing started.** A read-only capacity query lists individual SXM slots but no two-GPU SXM host. A100 PCIe 80GB has two-GPU stock listed at $2.38/hour combined on Community Cloud. A separate approval question is pending for that changed GPU variant (seven-hour GPU maximum $16.66 plus storage), versus H100 or waiting. Do not silently replace the approved SXM hardware or start a differently priced session.

The local guard's candidate configuration currently requests two SXMs, 200 GB data volume, 50 GB container disk, and a 25,200-second maximum session. Those settings are not evidence of an allocated pod. New RunPod measurements constitute a separately pinned platform cohort; do not merge partial Vista records into them.

### Latest status — November 11, 2:51 p.m. Central

Pilot **1135934** started November 10 at **9:28:53 p.m. Central** and Slurm reported it **COMPLETED** around **10:04 p.m.** (about 35 minutes). The remote manifest records 42 planned cells and a finish timestamp. The Mac transfer then failed with a broken connection; only **17/42 raw records** reached the local directory, so the pilot is **not locally verified or analyzed**, and **neither full batch was submitted**. This is a retrieval/advancement failure, not a reported GPU job failure.

A fresh access attempt on November 11 was refused because Vista is in maintenance mode, with an advertised **07:00–23:00 CST** window. Access is therefore currently blocked until the maintenance ends (scheduled 11 p.m. Central; restoration is not guaranteed at that exact time). The earlier transfer failure is not attributed to this later maintenance notice. Next step: resume copying the unchanged remote pilot, verify its complete sealed inventory and timing/scoring invariants on the Mac, then evaluate the existing full-run gate. Preserve the partial local copy and remote original; do not regenerate pilot outputs or treat partial records as full results. The prior local controller exited after the transfer failure and is not currently advancing the study.

### Questions and scope

1. Can each method faithfully represent these schemas and return a conforming document on the first attempt?
2. What are compilation, prefill, reasoning/decode and complete request costs in a single measured pass under a consistent machine/software configuration?
3. How much coverage requires equivalent schema rewrites, and which constraints still need mechanisms beyond ordinary grammar masking?

Keep the existing 24 stress cases, IDs 10, 12, 20, 25–45: **12 JSONSchemaBench and 12 SchemaBench** cases. The user has approved expanding the design with **20 easier cases from those same corpora**, for **44 schemas total**. The 44-case [manifest](suite44/tasks.json), [selection audit](suite44/selection_audit.json), 20 original easier schemas and validator-only witnesses are now frozen. The original 24 stress schema files are unchanged. The output task remains any valid instance, not factual/task-answer correctness. No custom filler is proposed. This broader, stratified suite still does not estimate production traffic frequencies.

### Easier comparison group: 20 additional corpus cases

Retain the original 24 as a separately reported stress group. Add **10 JSONSchemaBench + 10 SchemaBench** cases from the same pinned corpus revisions, excluding existing cases and exact/canonical schema duplicates. Preserve original source IDs, source links, dialects and complete assertions; do not simplify a difficult schema into an easy one. The 20 concrete source IDs are frozen in the [selection audit](suite44/selection_audit.json): eligible pools contained 371/721/51 JSONSchemaBench and 58/94/16 SchemaBench candidates for flat/nested/variant strata. No candidate was skipped for witness-construction failure, and no decoder/model outcome was used for selection.

Proposed strata (quotas are targets subject to available candidates):

| Easier stratum | JSONSchemaBench | SchemaBench | Structural target |
|---|---:|---:|---|
| Flat records | 4 | 4 | Root object with required scalar fields; no nested containers or unions |
| Modestly nested records / arrays | 4 | 4 | Maximum reachable data depth 2–4; no recursion; at most one union site with at most two alternatives |
| Small variant / conditional records | 2 | 2 | Maximum reachable data depth ≤4; no recursion; one explicit union or conditional site and at most two alternatives |
| Total | **10** | **10** | **20 easier controls**, in addition to the unchanged 24 stress cases |

For all strata, target at most 50 reachable assertion-bearing schema nodes and 12 declared properties per object after resolving references. Report required depth, potential depth, minimum legal witness depth, schema bytes/token length, branch counts, reference counts and keyword families separately; do not infer difficulty from nesting alone. Flat means JSON data depth 1 for a root object under the existing root-at-zero convention. These thresholds are proposed controls, not a literature-established definition of easy.

Selection is based on original structure **before any model results or backend compilation tests**. Eligible schemas must be well-formed, references resolvable and admit a nontrivial valid instance; exclude empty/boolean schemas and constant-only witnesses that require no meaningful generation. A witness check supports satisfiability but does not supply answers to generation. Retain ordinary patterns, bounds, optional fields, open maps and uniqueness when they occur; do not discard a structurally eligible schema merely because a decoder rejects it. Validate claimed witnesses against the frozen oracle; keep the source and concrete reason for each integrity exclusion.

Within each source/stratum, sample without replacement using a preregistered deterministic ordering of canonical schema hashes and a fixed selection salt. This sampling choice is not a repeated-generation seed axis. Do not hand-pick decoder-friendly examples. If a source/stratum has too few candidates, document the shortfall and revise the quota before freezing; do not silently relax structural thresholds. Record candidate-pool counts, selected IDs, inclusion criteria and duplicate/integrity exclusions. Corpus representativeness remains limited by these quotas and the original corpora's collection biases.

Report accuracy, coverage, setup and generation latency **separately for easier 20 and stress 24**, plus strata and matched-schema comparisons within each model. The optional 44-case aggregate must identify its artificial mixture; do not describe it as production-weighted accuracy. A failure on a simple record versus on a complex schema answers different questions.

The extra 20 have original-schema positive/negative fixtures and backend inputs that remove only nonasserting formats, **not new LMQL programs**. Expand the pilot with one easier case from each stratum on Qwen3-8B across all three modes, plus an easier case on each other model. Implementation is in `prepare_headroom_controls.py`, `run_headroom44.py`, the shared resident session, and `execute_headroom44_vista.sh`. Twenty-five relevant local tests and the 528-cell dry run passed; GPU instrumentation remains to be verified by the pilot.

### LMQL excluded from this revision

The user has narrowed the active comparison to unconstrained generation, XGrammar and llguidance. The existing [24 handwritten LMQL programs](manual/lmql/) and [prior pilot audit](../../results/20261110T050252Z__structured_generation_headroom_pilot/analysis/lmql_pilot_incomplete_audit.md) remain available for a future study; they are not executed, extended, loaded as runtime dependencies, or included in this runtime estimate. The earlier four-mode/two-pass proposal is superseded.

### Proposed execution grid and controls

| Axis / control | Proposed design |
|---|---|
| Platform | TACC Vista Grace Hopper nodes only; same GPU model, per-request GPU count, CPU allocation and memory budget for every mode/model |
| Models | Qwen/Qwen3-8B; Qwen/Qwen3-14B; mistralai/Mistral-7B-Instruct-v0.3; mistralai/Mistral-Small-24B-Instruct-2501 |
| Revisions | Freeze immutable revisions for all four before pilot; preserve existing revisions where available; never use an unrecorded moving model tag |
| Three modes | Unconstrained, XGrammar, strict llguidance; LMQL excluded |
| Passes | One first-attempt generation per model/schema/mode; instrument that same attempt; no warm rerun or separate timing pass |
| Grid | 4 models × 44 schemas × 3 modes × 1 pass = **528 planned records**, including explicit compilation rejections. Stress group: 288; easier group: 240. This is 62.5% fewer records than the superseded 1,408-cell design |
| Model execution | Same pinned container, BF16, Transformers backend and SDPA, batch size 1; resident model, one measured request/GPU at a time; no attention capture or quantization |
| Parallelism | Proposed two identical Vista nodes, sharded by whole model/schema blocks; keep every mode for a block on the same GPU. CPU compiler work must not compete with another measured request. More nodes require a revised resource plan |
| Reasoning | On, unconstrained, before final generation. Same prompt, template, reasoning boundary and reasoning budget across modes for a given model. Qwen native thinking; Mistral prompted scratchpad, explicitly labeled. These are not identical reasoning mechanisms across models |
| Sampling | Temperature 0.6, top-p 0.95, top-k 20; one recorded internal seed, no seed sweep. Same recorded RNG policy across modes; one timing sample is not a stability estimate |
| Limits | Proposed 4,096 reasoning + 4,096 aggregate proposed final tokens; 600 seconds/request. Check full prompt plus both budgets against every model's supported context before freezing; any needed budget change applies to all modes and is documented |
| XGrammar | Proposed 8 compiler threads on 8 allocated CPU cores; eager compilation for the main comparison, rather than the old one-thread setting. No dynamic-compilation or compile/reasoning-overlap subexperiment in this grid |
| Ordering | Preregister and balance mode order across schemas; fresh schema/matcher and request KV state for each cell, with no state reused from another mode/model/schema |
| Versions | Start from recorded XGrammar 0.2.8 and llguidance 1.9.1; do not include LMQL as a runtime dependency. Freeze exact platform-compatible builds/container digest before pilot; any changes create a disclosed new cohort |

Model-specific tokenizers/chat templates and native versus prompted reasoning are unavoidable differences in this proposal. Make **within-model mode comparisons** the primary performance result. Do not interpret cross-model times as a controlled reasoning-quality comparison. If identical reasoning protocol across all four is desired, a common prompted scratchpad is a separate design choice that also changes the Qwen baseline; it is not silently substituted.

### Single-pass timing and cache definitions

Each cell is one first-attempt generation with weights resident. Initialize imports, kernels and schema-independent tokenizer metadata outside request timing. Time schema normalization/representation loading, compilation and matcher setup separately, with no cached compilation/mask entries specific to that schema or its rules carried from other cells. Record cache policy; disclose any backend cache that cannot be isolated. This measures first-use schema cost in a warm service, not process/model cold start. Unconstrained generation has no schema compiler. Do not run a second generation to obtain timing.

Compilation/setup precedes reasoning, so its wall time is visible rather than overlapped. Reuse KV state normally within the same request; no prior answer or reasoning KV is reused across cells. A parser rejection produces one timed setup/compilation record and no model generation, not a successful low-latency answer. Keep rejection times and coverage distinct from generated-document performance.

Instrument the same attempt for: (1) normalization/setup/compilation CPU and wall time, (2) initial prompt prefill GPU time and input tokens, (3) reasoning decode time/tokens, (4) any final-prefix prefill or replay time/tokens, (5) final JSON decode time/tokens, (6) CPU mask construction, mask application/transfer and synchronization overhead where separately measurable, (7) time to first final token, total request wall time and peak memory. Distinguish CPU wall time from GPU event time and exclusive stages from nested subcomponents; do not add overlapping CPU/GPU timings as though all were serial. Prefer aggregate GPU timing events and boundary synchronization rather than adding a blocking synchronization at every token. Account for instrumentation overhead in the pilot.

Use the existing fresh-request seed policy and one first-attempt accuracy score. No repair, validation-driven feedback, extra measured seed, timing retry, or hidden successful rerun. Single-pass measurements cannot establish warm-cache gains or stable per-schema latency tails. The old cold/warm runs remain historical and must not be pooled with this cohort.

### How much must llguidance inputs change?

The latest cohort already used manually normalized inputs, not untouched schemas. [Existing rewrite ledger](manual/schema_rewrites.json) records disjoint-branch rewrites, closed presence-XOR expansion, conditional expansion for task 20, finite regex-backreference expansion, and other equivalence arguments. After those changes, strict llguidance compiled **15/24**, rejecting these remaining nine. Each diagnostic is only the first reported blocker: removing it can reveal more.

| Remaining cases | First observed blocker | Equivalent rewrite direction and limit |
|---|---|---|
| 30, 31, 36, 40 | Nontrivial `oneOf` | Disjoint alternatives can use `anyOf`. Overlapping alternatives require excluding values matching other branches, not just selecting one branch. Handwritten structural partitioning may work, but preserving optional/open fields and invalid opposite-branch values makes it case-specific. A generic `not` expansion is not useful if that backend cannot compile the resulting negations/intersections. No accepted rewrite is promised yet |
| 39, 42, 44 | `if` / `then` | Expand finite discriminator cases into complete branches carrying the original common constraints, missing-property behavior, `else`, optionality and open-field behavior. Potentially substantial duplication or branch explosion; audit each intersection rather than removing the condition |
| 25 | `propertyNames` | For supported regular key constraints, translate to an equivalent key regex with `patternProperties` and appropriate extra-key restrictions. Account for explicitly named keys, intersections and regex dialect. This may expose further unsupported features |
| 37 | `uniqueItems` | No general lossless ordinary-CFG encoding for equality/inequality of arbitrary unbounded JSON values. A genuinely finite allowed value domain can be enumerated at potentially large cost; this schema also permits arbitrary structured enum values. Capping lengths/depth or dropping uniqueness changes semantics and is disallowed |

Upstream [llguidance JSON Schema documentation](https://github.com/guidance-ai/llguidance/blob/main/docs/json_schema.md) distinguishes supported features and semantic departures; `lenient` and `coerce_one_of` are not exact coverage mechanisms. Current upstream documentation is context, not proof of behavior of the frozen 1.9.1 build.

**Proposed policy:** keep exactly three GPU modes. Use the existing inputs plus only audited, equivalent, backend-expressible rewrites; expose original and final input side by side. Report original/native compilation and rewritten compilation separately in the CPU coverage ledger, without adding another GPU axis. Preserve JSON value semantics; canonical serialization differences are recorded separately. Do not add a custom online uniqueness checker and call it stock llguidance. If an exact encoding remains unavailable, retain an unsupported record rather than weakening the schema.

Consequently, the amount of additional work is **not yet established**, and 24/24 llguidance coverage is not a promised outcome. Its own output grammar can accept a language broader/narrower than its input schema: equivalent source rewriting and faithful runtime enforcement require separate checks. This also applies to XGrammar warnings.

Record per task: original/backend files and hashes, change category, changed assertion sites, source/grammar size, branch-count growth, equivalence argument, positive/negative boundary fixtures, compile time/warnings, and prefix-enforced versus terminal-only versus unenforced assertions. Finite fixtures support an argument; they do not prove arbitrary-language equivalence. A successful post-generation check is not prefix enforcement.

### What accuracy and performance will mean

Score both easier and stress groups against each ORIGINAL schema/dialect with the frozen formats-off policy (no FormatChecker), strict duplicate-key detection, and the established Markdown-wrapper/escape-value distinctions. Record any schema pathology rather than repairing it silently: for example, task 30's format-only host `oneOf` has an impossible branch under this policy. A separate formats-on cohort would be a different experiment.

Report valid/24 for the stress group and valid/20 for the easier group, accepted-compilation coverage, faithfully represented coverage, and validity on the **same matched task subset** for mode comparisons. Accepted compilation alone is not faithful support. Classify serialization error, schema error with keyword/path, reasoning cutoff, final cutoff, timeout, unsupported input, and integration error separately. No model- or case-specific budget rescue.

Measure and report the single-pass components above, alongside paired within-model request overhead and valid-document throughput. Include all assigned attempt time for operational throughput and show coverage/rejection time separately. Report both the 24-case stress and 20-case easier groups. Different output lengths, reasoning and loops can change total latency; an end-to-end difference is not an isolated decoder speed measurement. Each schema has one observation, so report distributions across schemas rather than claiming repeated-run p95/p99 for an individual request.

Raw outputs, timing events, work counters, manifests and inventory seals are produced on Vista; sync to Mac, verify, then derive all graphs locally and wire the new study into the results website. Retain original schemas, actual backend inputs, per-attempt links, warnings and validation errors. No separate warm timing artifacts are expected.

### Execution-time estimate (planning, not a reservation)

**Full 528-cell study: approximately 2.5–4 hours on the proposed two identical Vista GH nodes**, excluding queue delays and implementation/schema-authoring time. Budget another **30–60 minutes of allocated pilot/smoke time**: roughly **3–5 hours of execution from pilot through full study**, excluding queues between allocations. Pull/verification/analysis on the Mac may add about 15–30 minutes if transfers and checks are clean; this is not GPU runtime. No live queue prediction or allocation has been obtained for this proposal.

| Full-study placement | Planning wall time, after allocation | Status |
|---|---|---|
| 1 GH GPU / node | About 4.5–7 hours | Serial reference, not the proposed placement |
| **2 identical GH GPUs / nodes** | **About 2.5–4 hours** | **Proposed** |
| 4 identical GH GPUs / nodes | About 1.5–2.5 hours | Alternative only; not requested/submitted by this update |

Evidence and assumptions: the latest Qwen3-8B three-mode primary pass over 24 stress schemas took **2,390.73 summed request-seconds (39.85 GPU-minutes)** across its H100/H200 workers, excluding model loading/orchestration. Repeating that stress workload for four equally fast models would be **2.66 GPU-hours**. The 20 easier schemas add **240 cells**; assuming 10–25 seconds per cell adds **0.67–1.67 GPU-hours**, for **3.32–4.32 GPU-hours** before model-size, Vista/platform and representation changes. Allow roughly **4–6 aggregate measured GPU-hours**, plus model loads, scheduling imbalance and runtime bookkeeping, to obtain the placement ranges above. Easier-case latency is an explicit assumption until those cases are selected and piloted.

The weekend four-model Vista study provides another anchor: the 24-case unconstrained passes took approximately **22.0, 26.2, 30.1 and 26.5 GPU-minutes** for Qwen3-8B, Qwen3-14B, Mistral-7B and Mistral-Small-24B respectively. Those runs had different prompting/runtime details; their llguidance arm rejected 17/24 inputs, so its short timings are not a forecast for today's better-covered representations. There is no measured Vista XGrammar timing across all four models yet. Compilation rewrites that admit more cases, long reasoning or final-token loops, large schemas and instrumentation may exceed the estimate. Do not promise completion from this extrapolation; replace it with pilot-derived per-model timings before sizing the full allocation. The 600-second/cell limit is a failure safeguard, not an expected latency.

### Is this relevant beyond edge cases?

The mechanisms are relevant; the 24-case frequency distribution is not established as representative.

| Setting | Concrete structural requirement | What this suite tests / does not establish |
|---|---|---|
| Document databases | Nested records, heterogeneous arrays, numeric/string bounds, exclusive variants, dependencies and unique arrays | MongoDB exposes `allOf`, `anyOf`, `oneOf`, dependencies, regex/bounds and `uniqueItems` in its JSON Schema subset. This supports structural relevance, not that every DB uses full modern JSON Schema or these exact 24 schemas. BSON types, transactions and cross-document constraints are outside this test |
| Tool and agent payloads | Required arguments, typed nested tool results, alternative request/result shapes | MCP defines tool input and optional output JSON Schemas. Our local type/branch/bounds problems transfer, but protocol adoption does not establish typical depth or keyword frequency |
| Agent-to-agent messages | Exactly one message content kind or stream update kind | A2A 1.0 requires a Part to select exactly one of text/raw/url/data and a StreamResponse to select exactly one of task/message/statusUpdate/artifactUpdate. This is a concrete production-protocol exclusivity requirement. Their envelopes can often be supplied deterministically, leaving payload/choice generation; they do not demonstrate that deeply nested biological schemas are common agent traffic |

Sources: [MongoDB supported JSON Schema keywords and omissions](https://www.mongodb.com/docs/manual/reference/operator/query/jsonschema/), [MCP tool inputs/outputs](https://modelcontextprotocol.io/specification/2025-06-18/server/tools), [A2A 1.0 data model](https://a2a-protocol.org/v1.0.0/specification/).

Do not optimize for schema IDs or count a repaired/hand-selected witness as solving a family. Organize findings by reusable mechanism: branch intersection/exclusion, conditional requirements, key-language constraints, uniqueness/state, nested references, and string/bound intersections. Distinguish structurally common cases from rare features, source-schema defects and oracle-policy artifacts. Later external-validity work should evaluate a frozen held-out sample of actual DB/tool/agent schemas and report feature frequencies and simple-schema controls. The newly approved easier 20 improve the contrast with stress cases but do not replace that held-out application evaluation. Schema conformance also cannot enforce that an agent chose the right tool, supplied a real identifier, observed authorization, or followed a cross-message protocol state machine without additional data/state checks.

### Pilot and approval boundary

Implementation approval received. Static fixtures/grid/timing tests passed; native GPU runtime and compilation checks are included in the queued pilot; one short Vista diagnostic/pilot on **1 GH node, proposed gh-dev partition, at most 60 minutes**, subject to then-current queue limits/account eligibility. Exercise every model and every mode on task 35, plus tasks 12/36/37/39 across modes on Qwen3-8B to cover bound loss, exact alternatives, uniqueness and conditions; one instrumented pass only. If these cells exceed the allocation, split into separately recorded short pilots rather than truncate and claim completion. Keep pilot cells separate from the 528 main records.

Pilot acceptance: immutable runtime/input hashes; comparable residency/device/backend; correct reasoning boundary and request cache isolation; correct work/timing counters; original-schema rescoring; truthful unsupported/schema failures; verified Mac inventory; no integration failures. Task failures are data, not grounds to choose easier tasks. Verify that prefill/decode/compile timing instrumentation does not introduce per-token blocking or hidden reruns. Replace the planning ranges above with per-model pilot timings before sizing the full allocation. LMQL is absent from this runtime forecast.

The authorized pipeline monitors pilot 1135934, pulls sealed raw data to the Mac, independently checks scores and GPU timing-event accounting, then gates the full run. Intended full placement is **two sequential gh-dev allocations, each 2 identical GH nodes for at most 2 hours**, using four disjoint logical schema shards. It submits neither full batch if pilot-projected shard duration exceeds 6,300 seconds (15-minute reserve); failures stop advancement without generation retries. Local controller: `benchmarking/grammar_headroom/headroom44_pipeline.py`; output ledger: `experiments/results/*__headroom44_vista_pipeline.jsonl`. Raw shards remain on Vista and are merged only as an exact 528-cell union. Analysis and plots run on the Mac, with easier/stress conformance panels and per-stage timing CSVs exposed on the results website. The user's project GPU authority controls who may submit after authorization; the skill's older manual-submission convention does not override it.

---

## Completed three-mode cohort (historical)

Date: 2026-11-09; completed 2026-11-10 Central. **All 144 records completed and passed independent Mac verification before the 10:30 a.m. target. Both GPUs are stopped. Three modes only: unconstrained, XGrammar, llguidance. LMQL is excluded.**

## Completed results

Qwen3-8B, reasoning on, one primary attempt for each of 24 schemas and three modes. The 72 warm measurements are separate timing generations and never improve the primary accuracy score.

| Mode | Valid / 24 primary cases | Finished but invalid | Budget exhausted | Schema input rejected |
|---|---:|---:|---:|---:|
| Unconstrained | 12 | 10 schema errors + 1 duplicate-key JSON error | 1 reasoning | 0 |
| XGrammar | 16 | 4 schema errors | 1 reasoning + 3 final-output | 0 |
| Strict llguidance | 14 | 0 | 1 reasoning | 9 |

Thus llguidance's 14 completed documents all validate, while nine schemas were rejected and one accepted case exhausted reasoning. XGrammar compiled all 24 inputs but returned four completed schema-invalid documents. This is a measurement of the pinned libraries and documented representations, not an optimal-representation or production-capability ceiling. Across the three primary outputs per schema, 19/24 schemas had at least one valid observed result; this observed union is not a deployable selector.

GPU measurements ran from **8:40 to 9:20:50 a.m. Central** (about 41 minutes). A temporary Mac network interruption affected result collection and shutdown, while the already submitted GPU workers continued and completed successfully. Both remote inventory seals and all frozen post-run source/schema hashes were verified; the original 144 outputs were recovered unchanged, with no generation repeated. The Mac's complete-grid, independent-score, conditions, budgets, native reasoning boundary and no-runtime-failure checks all passed. GPU stops were confirmed at approximately **9:35 a.m.**, after another verified guard sync; normal stopped-pod cleanup remains enabled. Listed GPU rates imply approximately **$11.54 GPU cost**, plus storage, below the $15.96 cap.

Results: [website](http://127.0.0.1:8771/?v=three#study=20261110T144005Z__structured_generation_headroom_full), [all attempt links](../../results/20261110T144005Z__structured_generation_headroom_full/analysis/attempts.csv), [30 primary failures with rule/path/warning evidence and website links](../../results/20261110T144005Z__structured_generation_headroom_full/analysis/primary_failures.csv), [conformance plot](../../results/20261110T144005Z__structured_generation_headroom_full/analysis/performance.png), [hardware-separated timing plot](../../results/20261110T144005Z__structured_generation_headroom_full/analysis/hardware_timing.png), [hardware timing CSV](../../results/20261110T144005Z__structured_generation_headroom_full/analysis/hardware_attempts.csv).

Concrete XGrammar failures include schema 12's nine-digit additional identifier under a required minimum length of 11 (the compiler explicitly warned that it ignored the length bound), schema 36's exclusive `oneOf` menu alternatives (the compiler warned it fell back to `anyOf`), and schema 39's wrong `cluster.genes` type under the original schema (an `allOf` support warning was retained). These are completed schema violations, separate from token-budget failures. All three methods exhausted the reasoning budget on schema 32 before a final document. Timing includes the common HF/SDPA harness and differing generated outputs; H100/H200 cases are disjoint, so these figures do not establish a controlled cross-GPU speedup.

### Per-schema performance

The hardware report also exports [one primary latency bar per schema and mode](../../results/20261110T144005Z__structured_generation_headroom_full/analysis/schema_latency.png), [primary setup/reasoning/JSON-generation components](../../results/20261110T144005Z__structured_generation_headroom_full/analysis/schema_timing_primary.png), and [the separate warm pass components](../../results/20261110T144005Z__structured_generation_headroom_full/analysis/schema_timing_warm.png), each as PNG and PDF. GPU panels retain their actual schema assignments. Both phases share a time scale. `R` identifies input rejection, `B` a budget/context limit, and `!` a completed invalid output; other bars are valid. Rejections retain their measured setup time and are marked explicitly. The website Overview exposes these figures and downloads. Raw timing rows and attempt links remain in `hardware_attempts.csv`.

| GPU | Unconstrained final tokens/s | XGrammar final tokens/s | llguidance final tokens/s |
|---|---:|---:|---:|
| H100 | 55.82 | 54.07 | 56.11 |
| H200 | 52.59 | 52.22 | 52.94 |

These are primary-request medians when final generation occurred. Unsupported and no-final-generation cases do not enter the token-rate medians. The rates include this HF harness's token loop; compare modes within a GPU and inspect differing output lengths and validity.

- **Schema 37 / H200 / XGrammar:** 71.76s primary request = 36.30s setup, 34.95s reasoning and 0.51s JSON generation. The compiler alone took 35.81s. Warm setup was 0.0017s; total warm time was 37.83s, with the same 26 generated final tokens.
- **Schema 38 / H100:** unconstrained 26.61s and llguidance 27.79s, both valid; XGrammar 129.57s and final-token-budget exhaustion. XGrammar spent 30.57s in setup and 80.33s generating 4,096 tokens, versus 417 tokens for unconstrained. Warm XGrammar setup fell to 0.0026s, but the 4,096-token loop remained (97.50s total).
- **Schema 32 / H100:** all three modes spent approximately 72–73s reasoning and produced no final document. The bars expose a reasoning-budget failure separately from final decoding.

Across the 12 primary schemas on H100, XGrammar added 253.65 request-seconds over unconstrained: 112.70s additional setup and 142.30s additional final-generation time, offset by slightly shorter reasoning. On H200's different 12 schemas, the extra 182.57s comprised 126.00s additional setup and 63.48s additional final generation, offset by about 6.91s shorter reasoning. These measured component differences describe the workload; output lengths vary, so they are not an isolated per-token decoder-overhead benchmark. `hardware_groups.json` now retains component totals and percentages for reproducible aggregation.

## RunPod execution record

TACC full job **1134256 was canceled before allocation** after RunPod replacements were secured. Its monitor was stopped to prevent a duplicate second submission. The completed Vista pilot remains separate evidence.

Two guarded instances were used: **H100 `se07jsmvzr4751` ($3.99/hour)**, created 8:17:22 a.m. Central, and **H200 `wt7mfyqjfl7mnf` ($5.29/hour)**, created 8:23:16 a.m. Both had one GPU, pinned Torch `2.8.0.dev20250319+cu128` and the same decoder/model versions. RunPod rejected the requested second H100 and both one-/two-GPU A100 allocations; catalog stock was not sufficient to secure those instances. The H200 replaced that unavailable capacity. Both guards had an exact **10:00 a.m. Central stop deadline**; both stopped earlier after recovery and verification. The original **$15.96 GPU cap**, excluding storage, was respected. Guard protection stays enabled for stopped-pod cleanup.

The pilot is **`20261110T142924Z__structured_generation_headroom_pilot`**: all 18 records passed Mac inventory, independent scoring, budget and condition checks. Full cohort **`20261110T144005Z__structured_generation_headroom_full`** started at **8:40 a.m. Central**, with **144 records, 24 schemas × three modes × primary/warm**. The hardware-specific forecast is **3,980.7 seconds (66m21s)** for the slower worker, including its 20% margin and five-minute reserve; estimated GPU completion is approximately **9:47 a.m.** Every schema's modes and timing phases stay on the same GPU. Report H100/H200 latency separately because the two GPUs receive different schema subsets; do not interpret their pooled latency as a single-device speed claim. Generation and scoring algorithms, original schemas, reasoning, sampling and token budgets are unchanged. The H200 passed the same actual GPU pilot gate. No LMQL package, program or generation path is installed or executed.

The local coordinator is `benchmarking.grammar_headroom.runpod_three_mode_pipeline --session /tmp/structured-three-mode-runpod-session.json`. Its PID/log are `/tmp/structured-three-mode-runpod-monitor.pid` and `/tmp/structured-three-mode-runpod-monitor.log`; do not start a second coordinator. It checks each maintained guard's pod/endpoint, runs setup once per pod, launches disjoint GPU worker shards, verifies each remote inventory seal after transfer, merges only unchanged raw bytes on the Mac with source inventory provenance, and independently scores/publishes the merged cohort. It gates full execution on the measured hardware-specific pilot forecast and unchanged source/input hashes. Both GPUs stop on completion, failure or deadline. Hardware-separated performance data is retained under each cohort's `analysis/`.

Run `benchmarking.grammar_headroom.three_mode_hardware_report --run-dir <verified-Mac-run>` after analysis (the maintained coordinator now does this automatically). It exports hardware-specific CSV/JSON and timing PNG/PDF; the website conditionally replaces pooled timing with this report and exposes its downloads. The coordinator used for this run predates that postprocessing call, so its pilot/full hardware reports were invoked locally after verified pulls. H100 inactivity protection was 30 minutes; H200 used 45 minutes while its completed shard awaited the slower GPU, preserving access for final transfer. Neither lifecycle guard was disabled. On independently verified success with at least three minutes before the deadline, the per-session guard configuration selects normal sync-before-stop instead of immediate deadline stopping; this preserved verified backup copies and enabled the standard 30-minute stopped-volume cleanup. Failures and deadline pressure retain immediate stopping.

## Previous three-mode Vista attempt

Keep Qwen3-8B, the original 24 schemas, unconstrained reasoning, original-schema scoring, existing audited XGrammar/strict llguidance inputs and all generation budgets. Exclude LMQL entirely from generation and runtime dependencies. The full grid is **72 primary attempts + 72 separate warm-cache timing generations = 144 records**. Split complete schema blocks across two GH200 nodes, one measured request per GPU at a time; never distribute one model across nodes. Keep cold/warm phases and all three modes for a schema on the same worker.

Run a platform pilot first: schemas 10/35/38/40/44 × three modes, plus three warm schema-35 generations (18 records), on **two `gh-dev` nodes, requesting 30 minutes** if the live partition permits. Pull raw artifacts to the Mac, verify the inventory, independently recompute scores and inspect timing before submitting the full run. Request two dev nodes for up to two hours for the full run only if the GH200 pilot forecast fits the actual partition limit. Do not assume GH200 and H100 latency match; the H100 no-LMQL estimate is about 2h35 on one GPU, approximately 78 minutes under ideal two-way balance, including its margin. Report live Slurm start predictions as estimates, not reservations. The historical four-mode pilot and LMQL authoring/audits below remain separate evidence and do not enter this revised study's accuracy denominator.

Vista pilot **1134222** was submitted November 10 at **7:15:48 a.m. Central**, started **7:16:44 a.m.** (56-second queue wait), and allocated `c642-[002,022]`: two GH200 120GB nodes, eight CPU cores per worker, 30-minute limit. Both platform contracts passed. It completed in **17m37s**; all 18 records and the raw inventory passed independent Mac verification. [Pilot website](http://127.0.0.1:8771/?v=three#study=20261110T131651Z__structured_generation_headroom_pilot). Slurm's `qdevelopment` limit is two hours with one running job per user, so use two consecutive two-node jobs rather than concurrent jobs. Logs and workflow hashes are recorded in `experiments/results/*__structured_generation_vista_pipeline.jsonl`.

The verified GH200 forecast is **8,610.8 seconds (2h23m31s)** for the full study with its margin, so the monitor chose two batches, each requesting **90 minutes**. First batch **1134256** was submitted at approximately **7:34:43 a.m. Central**, with full cohort `20261110T133442Z__structured_generation_headroom_full`. At **7:37:50 a.m.**, Slurm predicted a **12:20 p.m.** start (about 4h42m queue wait); this is an estimate, not a reservation. The monitor recovered from a just-submitted-job accounting delay by attaching to this existing job, without resubmitting it. It submits batch two only after batch one completes and measured input hashes remain unchanged. Current recovery command: `.venv-structured-gen/bin/python -u -m benchmarking.grammar_headroom.vista_structured_pipeline --pilot-job 1134222 --verified-pilot experiments/results/20261110T131651Z__structured_generation_headroom_pilot --resume-full-job 1134256 --full-run-name 20261110T133442Z__structured_generation_headroom_full`. Do not run a second monitor concurrently; its PID/log are `/tmp/structured-three-mode-vista-monitor.pid` and `/tmp/structured-three-mode-vista-monitor.log`.

If the GH200 forecast exceeds one dev allocation, keep two concurrent physical nodes and split the full study into **four logical schema shards across two consecutive two-node jobs**. Each logical shard owns six schemas, all three modes and both primary/warm phases (36 records). The first job stages shards 0/1 and inventories their raw artifacts; the second stages shards 2/3 and merges all four with the existing exact-disjoint-cohort checker. Do not restart a shard, repair an output or reselect an answer. This keeps the complete 144-record study and per-schema warm caches intact. A batch requests 90 minutes if its forecast plus the 15-minute reserve fits, otherwise two hours; block if even two batches cannot fit. The monitor checks unchanged measured inputs before each submission, transfers only the revised allocation launcher after the pilot ends, then pulls, verifies and analyzes the canonical full dataset on the Mac. The manifest's four workers in this case mean four logical shards, not four simultaneously allocated GPUs. No generation or scoring algorithm changes between pilot and full.

The user confirmed the revised configuration/presentation, authorized three parallel agents for manual authoring, then explicitly authorized GPU use and smoke/pilot/full execution. Fresh pod `zj633j1rqhfa7b` was created at 2026-11-10 04:22:27 UTC: one H100 80GB, $3.99/hour, five-hour session cap (09:22:27 UTC). Setup overlaps final CPU checks. The maintained guard is enabled with a dedicated study identity; other pods are outside this session. Start generation only after the CPU checks and frozen-input synchronization pass.

## Historical four-mode RunPod pilot (superseded)

Frozen measurement release: `6d6de71a`. [Smoke](../../results/20261110T045304Z__structured_generation_headroom_smoke/analysis/validation.json): four modes on schema 35. [Pilot](../../results/20261110T050252Z__structured_generation_headroom_pilot/analysis/validation.json): five schemas × four modes, plus four separate warm-cache generations on schema 35. All 24 pilot records passed inventory, independent score recomputation, conditions, budget and reasoning-boundary checks. These are **24 attempts, not the full 24-schema suite**.

| Mode | Valid primary attempts | Other primary outcomes | Median generated-request seconds |
|---|---:|---|---:|
| Unconstrained | 3/5 | 2 schema errors | 30.1 |
| XGrammar | 3/5 | 2 token-budget exhaustions | 77.9 |
| Strict llguidance | 2/5 | 1 token-budget exhaustion, 2 compilation rejections | 32.2 |
| Handwritten upstream LMQL | 0/5 | 5 token-budget exhaustions | 372.7 |

Timing includes reasoning and final output; llguidance's compilation-only rejections are excluded from its latency median. These are different generated documents, not a fixed-output speed benchmark. The corrected cold/warm graph matches the same task and internal seed; this pilot has only one such schema per mode. A small pilot is not an estimate of full-suite or production accuracy.

The launcher projected **30,906 seconds (8.59 hours)** for the 192-cell full study, including its safety margin, against 12,299 seconds remaining in this session. It refused to launch the full phase, synchronized and verified artifacts, and stopped the pod at **05:58:10 UTC**. A new billed session requires separate authorization; do not resume or silently shorten the study. The maintained guard remains enabled for stopped-pod cleanup.

Results: [website](http://127.0.0.1:8771/?v=manual#study=20261110T050252Z__structured_generation_headroom_pilot), [attempts and individual website links](../../results/20261110T050252Z__structured_generation_headroom_pilot/analysis/attempts.csv), [conformance plot](../../results/20261110T050252Z__structured_generation_headroom_pilot/analysis/performance.png), [timing plot](../../results/20261110T050252Z__structured_generation_headroom_pilot/analysis/timing.png).

Two independent smoke diagnostics are important before interpreting these scores:

- [XGrammar/llguidance prefix loop](../../results/20261110T045304Z__structured_generation_headroom_smoke/analysis/native_prefix_trap_audit.md): the model omitted a slash in an Iglu criterion. More digits/hyphens remain legal prefixes; closing the string is forbidden. Both libraries admit a valid completion, but the model repeats until its budget ends.
- [Native LMQL enum overacceptance](../../results/20261110T045304Z__structured_generation_headroom_smoke/analysis/native_lmql_enum_audit.md): the pinned upstream regex prefix consumer admits `""` for a declared `"(pojo|json)"` value. This reproduces on CPU without the bridge or GPU. It is a native enforcement defect, not a relaxed handwritten requirement. The recorded primary outcome remains incomplete, with this separate proven violation.

LMQL latency is specific to the resident upstream Transformers backend and native 16-token chunks. Repeated full prefills and discarded proposals are counted; do not generalize the number to every LMQL serving backend. Compilation and finite oracle probes establish neither complete native enforcement nor a proof of language equivalence.

The five LMQL failures are not all native-library defects. In task 44 the handwritten program uses a syntax-constrained array followed by a completed-array check; a numeric first item violates the schema's required object type but does not trigger that check until the array finishes. This is a limitation of this manual enforcement placement. Do not present the pilot as an optimal LMQL implementation or capability ceiling. A [CPU-tested equivalent encoding for task 35's two-value branch](../../results/20261110T050252Z__structured_generation_headroom_pilot/analysis/lmql_enum_workaround_cpu/audit.md) avoids the observed quoted-enum bug by supplying quotes and generating an unquoted word. It has not been applied to measured inputs and does not establish a fix for all 24 programs. Any revised encoding requires a new audited cohort and smoke/pilot before full execution.

Post-run local audits: [all five LMQL incompletes and work counts](../../results/20261110T050252Z__structured_generation_headroom_pilot/analysis/lmql_pilot_incomplete_audit.md), and [schema 38 XGrammar/llguidance divergence](../../results/20261110T050252Z__structured_generation_headroom_pilot/analysis/schema38_backend_divergence_audit.md). The latter separates proven pattern underacceptance from a later legally completable whitespace loop; it does not claim the first difference caused the later loop.

## Question

For the same 24 difficult JSON schemas, how often does each system return an instance conforming to the original schema, how much of the suite can it faithfully represent, and what are its generation and setup costs?

This measures schema conformance, not correctness on a downstream application. The task is to produce any valid instance. The selected stress suite does not estimate real-world schema frequencies.

## Confirmed configuration

| Setting | Proposed value |
|---|---|
| Model | Qwen/Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218` |
| Tasks | Same 24 original schemas: IDs 10, 12, 20, 25–45 |
| Modes | Unconstrained; XGrammar; strict llguidance; LMQL excluded |
| Reasoning | On in every mode; unconstrained until the native closing-thinking token |
| Final answer | Only this phase receives masks or LMQL program execution |
| Main accuracy trial | One attempt per schema/mode: 72 cells, no repeated seed trials |
| Warm timing trial | One separate fresh generation per schema/mode with cached schema setup: another 72 cells; not a repair attempt |
| Sampling | Temperature 0.6, top-p 0.95, top-k 20; fixed internal seed 0 for reproducibility |
| Budgets | 4,096 reasoning tokens; 4,096 aggregate model-generated final tokens, including discarded speculative tokens; 600 seconds per request |
| Execution | BF16, SDPA, batch size one, one measured request at a time; no attention capture |
| Pilot | Five schemas: 10, 35, 38, 40, 44 across three modes; plus three warm measurements of schema 35. Separate from main results |
| Retries | No repair, validator feedback, or retry selected for success. Native speculation is allowed and all its work is counted |
| Workflow | CPU audit → user confirmation → GPU pilot → raw data synced to Mac and checked → full run within the approved session → Mac analysis and website |

The 144 planned main cells include unsupported cases, which produce explicit coverage records without generation. Pilot cells are additional. The GH200 pilot determines the Vista runtime forecast.

Frozen inputs: [task manifest](../20261108__schema_stress_24/tasks.json), [original schemas](../20261108__schema_stress_24/schemas/), and evaluator-only examples in that same suite. Manifest SHA-256: `08dbcbd779397afd179ef4e4d43484c9b9773c080b35e3d305cab62388262f24`. Gold examples are never given to the model or program authoring runtime as generation inputs.

## Exactly what each system receives

Every mode receives the identical task instruction and complete ORIGINAL JSON Schema for reasoning:

> Produce one JSON instance that validates against the following schema. Any valid instance is acceptable. Reason about its requirements before answering. Return only the JSON instance as your final answer.

Each request generates its own reasoning. Preserve that reasoning in the context for final generation. Do not replace it with a gold plan. Use Qwen's official thinking template and actual `</think>` token boundary; missing boundary is reasoning incompleteness, not permission to force-close thinking.

| Mode | What the model generates in the final phase | What the runtime receives or supplies |
|---|---|---|
| Unconstrained | All JSON text | No final constraint input |
| XGrammar | JSON under native token masks | Original JSON Schema where adequate; otherwise a manually authored equivalent schema or EBNF accepted by XGrammar |
| llguidance | JSON under native token masks | Original JSON Schema where adequate; otherwise a manually authored equivalent schema or Lark grammar accepted by llguidance |
| LMQL | Values and structural choices requested by a handwritten program | A separate handwritten LMQL program per schema; it emits fixed structure and uses upstream constraints/control flow for model-selected values and branches |

The XGrammar/llguidance grammar and LMQL source are inputs to their runtimes, not text merely pasted into the model prompt. LMQL emits its literal JSON scaffold into the model context as execution proceeds. Preserve the original prompt and completed reasoning across its calls. This program-driven interface is an explicit difference from whole-document masking; do not describe all four modes as identical prompting.

No automatic JSON-Schema-to-LMQL translator, generic schema compiler, or custom filler is part of this revision. The former Outlines-to-regex LMQL bridge is excluded. Its rejection of 23 schemas is NOT a measurement of handwritten LMQL coverage.

## What manual rewriting is allowed to do

Manually re-express requirements without changing the allowed JSON data. Canonical property order and whitespace are permitted serialization conventions and must be recorded. Do not remove assertions, forbid legal optional fields or empty arrays, fix unconstrained values, preselect an easy branch, or replace a schema with one valid witness.

Known keys, punctuation and values fixed by `const` or a singleton enum may be emitted by a program. If a schema admits several alternatives, the model must retain those alternatives. Exact `oneOf` requires matching exactly one branch, not merely choosing one branch to generate from. Open objects must remain open; recursive structures must not acquire an arbitrary depth cap through translation. String patterns apply to decoded strings, not just their raw JSON escape spelling.

For each task, save the original source reference, handwritten `.lmql` program, exact XGrammar/llguidance inputs, a requirement-to-encoding table, and known limitations. Prefer native JSON Schema for XGrammar/llguidance when it fully represents the requirements. Rewrite only where necessary and document why. No silent lenient/coerced fallback is a faithful representation.

Native library settings are part of the audit, not evidence of correctness. In particular, XGrammar's `strict_mode` option must not be mistaken for full JSON Schema enforcement; options that change additional-property semantics need checking. The old llguidance `lenient=True, coerce_one_of=True` policy is not silently carried forward as full support. Record the exact settings and every ignored-keyword warning. A compiled representation with unenforced requirements is partial coverage, even if some outputs happen to validate.

Input-rewrite equivalence and native enforcement are distinct. Record strict native compilation failures as coverage outcomes; measure outputs from compilable inputs against the ORIGINAL schema, retaining warnings and exposed enforcement gaps. Do not loosen assertions, enable llguidance coercion, or present successful compilation as faithful enforcement. Native XGrammar warning/failure cases remain visible in the four-mode headroom comparison. No custom mask engine is substituted.

### Concrete presentation example: task 35

[Original PII pseudonymization schema](../20261108__schema_stress_24/schemas/benchmark-stress-35.schema.json).

A handwritten LMQL program can supply the required root keys, braces, the `strategy.pseudonymize` nesting, and matching punctuation. The model chooses both boolean values, unrestricted strings, the hash-function enum, and whether each PII entry is a `pojo` or `json` entry. The array must allow zero entries. Selecting `pojo` causes the program to emit its required `field` key and request an allowed enum value. Selecting `json` causes it to emit `field`, `jsonPath`, and `schemaCriterion`, with all three corresponding restrictions enforced by the native program if possible.

The root `name` and `vendor` descriptions are NOT `const` constraints: their values must remain choices. The Iglu pattern requires three slash-separated components before its version. A program that inserts a particular example string or allows only the `pojo` branch is not an equivalent implementation. JSON escaping and the two string patterns require dedicated native-runtime checks; the [handwritten program](manual/lmql/benchmark-stress-35.lmql) now has CPU compilation, scalar-prefix and scaffold checks, while generated accuracy remains unmeasured.

For XGrammar/llguidance, try the original schema and inspect these same requirements. If the presence-exclusive `oneOf` is not enforced, a manual equivalent alternative must both require the selected key and forbid its opposite. Merely converting `oneOf` to `anyOf` is insufficient in general.

## CPU checks before execution

1. Hand-author the per-case representations; do not generate them by walking the schema.
2. Compile using actual upstream runtimes; record pinned versions, source hashes, settings, warnings, and exact input files.
3. Map every formal assertion to its enforcement mechanism, especially branch exclusion, optionality, open objects, recursion, uniqueness, numeric bounds, and decoded-string patterns.
4. Run positive, negative and targeted corner-case probes using the original independent validator as oracle. Keep evaluator examples out of generation prompts. Finite probes provide evidence, not a proof of equivalence.
5. Review unsupported requirements and actual model-visible prefixes before freezing the pack and requesting GPU approval.

Existing dependencies are XGrammar 0.2.8, llguidance 1.9.1, and upstream LMQL commit `fc8edd4457dc5a5e4e595302166bec797582bf53`. These are the frozen runtime pins for this revision. Compatibility fixes and any version changes must be disclosed; do not silently repair a native constraint algorithm. The old LMQL regex regression remains a diagnostic, not permission to substitute our own regex engine.

**Readiness:** all 24 handwritten LMQL programs and sidecars are authored. Per-case requirements, native CPU fixtures, independent oracle checks and source hashes are recorded in the [manual input ledger](manual/README.md). The runner now uses these files exclusively; the old automatic bridge is excluded. Final CPU release checks and input synchronization precede the smoke run. Missing authoring work is never reported as library noncoverage.

## Scoring and error taxonomy

Score returned data against the ORIGINAL schema with the corresponding jsonschema dialect, independently of every generation backend. Record JSON syntax validity separately from schema validity. Nonasserting annotations such as descriptions are not extra validation rules. Record the format-assertion policy explicitly.

| Outcome | Meaning |
|---|---|
| Valid | Completed output parses and satisfies original formal assertions |
| Serialization error | Malformed JSON, invalid escape, duplicate keys, non-JSON values, or interface wrapping; show the exact issue separately |
| Schema error | Parsed JSON violates required keys, types, additional properties, branch rules, patterns, bounds, uniqueness, or another assertion; save keyword and instance/schema paths |
| Incomplete | Reasoning/final token budget, deadline, context limit, or missing completion |
| Completed-value check failure | A handwritten LMQL check rejects a completed value and ends the attempt immediately; no repair/retry, and this is a failure in the primary denominator |
| Unsupported/partial representation | No faithful encoding established, compilation rejected, or a known assertion is unenforced; name the exact requirement |
| Integration failure | Runtime/transport/library failure; do not classify it as model nonconformance |

Markdown fences are shown as an interface-wrapping issue, not a schema error. Report raw JSON parseability and schema validity after removing only a single enclosing Markdown code fence separately, honoring the user's distinction. No string-value repair, escape normalization, field insertion, or other correction is permitted. An escaped-value issue that changes a formally restricted value remains a schema failure with an escape/value sublabel.

Report both (a) valid results over all 24 tasks and (b) valid results among faithfully supported tasks, alongside the coverage denominator. Do not pool incomplete or unsupported outcomes into an unexplained invalid bar. Show exact failures and manual inputs in the website.

## Performance and artifacts

Measure schema/program setup and compilation, reasoning, final generation, end-to-end request latency, warm setup, actual model-generated tokens including discarded speculative work, forced content, model forward/prefill work, peak allocated GPU memory and valid documents per second. LMQL's inserted text is not generated-token throughput. Its native insertion counter includes returned-child reinsertion and controls, not unique free scaffold tokens. Local child query compilation and completed-value checks can occur inside `T_final`; label this final-program execution time, not pure GPU decode time. End-to-end latency and actual model forward/prefill work include all of it. Separate model loading from request timing. Warm means cached schema/program setup with a fresh request and fresh matcher/program state, not reused answers or KV state from the cold request.

Persist raw prompts, reasoning, outputs, native program/grammar inputs, timings, warnings, work counters, source hashes and error paths. Raw GPU artifacts stay remote until synced and verified on the Mac. Derive analyses and plots on the Mac only. Add the revised cohort to the results website with original schemas, manual representations, per-attempt errors and timing details. Do not pool the interrupted automated-translation pilots with this new cohort.

## Superseded work

The [archived automatic-translation specification](ARCHIVED_AUTOMATIC_EXPERIMENT.md) and previous raw runs are retained for provenance only. They do not implement this manual study. WGrammar remains excluded under the previously agreed public-code availability policy; JSONformer and SGLang jump-forward are not additional arms in this proposal.

## Historical LMQL enforcement and composition details (excluded)

Each program supplies fixed structure and retains genuine choices. Native REGEX/membership operators constrain syntax and supported local values. Complex assertions may be checked by ordinary handwritten Python functions after a subtree completes: no schema is loaded or interpreted by those generation-time checks. A failed check raises `ManualConstraintDeadEnd`, records the violated keyword/path and raw partial output, and ends the first attempt as `constraint_failure`. The headline rate includes these failures; do not claim 100% success by conditioning on returned documents. Case notes identify prefix masks versus completed-value checks.

The native compiler changes some escaped literals, so handwritten regex constants are supplied as exact external data in `.patterns.json`. There is no JSON-Schema-to-LMQL translator. Shared helpers are handwritten LMQL queries using upstream operators and control flow, not a replacement decoder. Calls use the standard async Python SDK with the entire current prefix, same resident model, output writer and context limit; returned content is inserted into the parent program. This avoids a reproduced nested-macro failure without patching the compiler or decoding algorithms. Every model forward, discarded proposal, repeated prefill and child setup is measured. No child call repeats reasoning or repairs a failed value.

Mechanical backend-input cleanup removes only nonasserting `format` annotations at actual schema positions, including referenced definitions. This prevents a backend from strengthening the declared formats-off oracle. All assertion rewrites are recorded case by case in `manual/schema_rewrites.json`. Original schemas remain model/scoring inputs. The complete runtime code and manual inputs are snapshotted in each measured run and shown through the results site.

CPU release audit: [20261110T044100Z summary](../../results/20261110T044100Z__structured_generation_manual_preflight_release/summary.json): stable source snapshot, 257 core oracle agreements, 20 supplementary probes, zero original/manual validator disagreements. All24 handwritten programs compile; strict library compile/enforcement outcomes remain separate. The temporary generation hold was removed after these checks and native whole-program fixtures.
