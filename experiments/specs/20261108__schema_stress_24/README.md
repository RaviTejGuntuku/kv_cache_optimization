# Expanded first-attempt schema study: 24 diverse benchmark schemas

**Completed: 384/384 full-study attempts on four-node Vista `gh-dev` task sharding.** Canonical run `20261109T091632Z__schema_stress_full` passed raw-inventory and independent scoring checks on the Mac. [Results website](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full) · [384 attempt links (CSV)](../../results/20261109T091632Z__schema_stress_full/analysis/attempts.csv). RunPod pricing below is a considered alternative; no new billed session was started.

User approved 24 diverse stress cases on November 8, 2026, with depth reported separately. This extends the implemented four-condition experiment described in [the main protocol](../../../docs/schema_benchmark_first_attempt_experiment.md). The original three-schema spec and all previous results remain frozen.

**Method correction:** the user requested an existing filler implementation, not a custom filler. This run used the custom typed-value interface described below; **Jsonformer was not executed**. Its filler results must not be attributed to Jsonformer or treated as the requested literature-method comparison. The [method comparison figure](../../results/20261109T091632Z__schema_stress_full/analysis/method_comparison.png) excludes the custom filler and explicitly marks Jsonformer as unmeasured. Reproduce it with `.venv-grammar/bin/python -m benchmarking.grammar_headroom.plot_schema_method_comparison`. The figure separates malformed JSON, parseable schema violations, noncompletion and unsupported schemas, with a second panel restricted to the same seven schemas accepted by llguidance.

## Scope and selection

12 JSONSchemaBench test schemas + 12 SchemaBench Complex schemas, selected from the cached 331 screened candidates. Original schemas are unchanged, retain source URLs/revisions/Drive IDs, and reject all six trivial values. Each has an independently checked valid witness and negative examples. Witnesses are evaluator-only; any valid instance passes. We do not feed them to models or fill slots with them.

Required-depth estimates: 13 at depth 3, 8 at depth 4, and one each at depths 6, 7 and 8. The estimate is a screening heuristic, not a proven minimum. Reachable branches/conditions may be optional; report actual output depth separately. We retain distinct application families and include a recursive schema. The 24 cases are not claimed to force every listed constraint or to exhaust JSON Schema. Prior model outcomes were not used to select additions; the original three remain explicit anchors. One further candidate estimated at depth 6 was excluded because an independently valid witness has not been established.

## Frozen execution design

Same four pinned models, BF16, SDPA, greedy generation and independent jsonschema 4.25.1 oracle as the main protocol. Reasoning on in every condition. Four conditions: organic/filler × masking off/on. No attention recording, validator feedback, retries, answer repair or quantization. Keep the 4,096 reasoning and 4,096 aggregate final/control token budgets; record truncation separately. The filler remains a typed-value chat interface, not direct prefix infilling. Local masks do not prove arbitrary parent-constraint soundness. Format annotations remain nonasserting. Reject duplicate keys as a separate serialization-policy subtype, and distinguish unsupported compilation from invalid generated instances.

Full grid: **384 cells = 24 × 4 × 4**. Rerun the original three within the same new GPU cohort; never pool old H100 rows into an A100 accuracy/latency comparison. This is a new frozen study, not per-answer retry selection.

Pilot: 16 cells, all four conditions for each model. Qwen3-8B tests NetSimulyzer's condition-heavy schema; Qwen3-14B tests NVIDIA's branch-heavy configuration; Mistral-7B tests the recursive TwinCAT schema; Mistral-24B tests the deeply required court schema. Full gate requires complete raw records, no runtime/compiler failures, intact hashes, valid reasoning boundaries, token accounting and independently recomputed scores. Invalid model answers, unsupported features, incomplete output and control failures are measured outcomes. After verified pull, inspect memory/access on the actual GPU before scaling.

Raw measurements stay on GPU until copied to the Mac and inventory-verified. Analysis, plots and CSV links are generated on the Mac; the existing results site automatically discovers verified runs. Preserve every pilot independently. Vista allocations end with their jobs. If using the RunPod alternative, stop the pod after verified full publication and keep the lifecycle guard enabled throughout.

## Time, hardware and billing plan

The measured H100 three-schema full run took 32m45s. Linear scaling gives 4h22m for 24 schemas before setup/pilot/transfer; new case complexity and compiler coverage can change this substantially. Provisionally budget 4–6 GPU hours on H100, and 6–10 on A100 80GB, with setup/transfer extra. A100 speed is an assumption until the new pilot; no measured cross-GPU speedup is claimed. The A100 is expected to fit the same models without quantization because it has 80GB, as did the H100; the pilot must confirm actual peak-memory headroom.

At the November 8 9:24 p.m. Central live RunPod quote: secure A100 SXM/PCIe 80GB $1.79/h (low stock), H100 SXM 80GB $3.99/h (high stock). A100 is cheaper if end-to-end billed runtime stays below 3.99/1.79 = 2.23 times H100 runtime. Expected A100 GPU cost for 6–10 hours: $10.74–$17.90 plus storage. Proposed new billed session: **one A100 80GB, ten-hour hard limit, maximum $17.90 GPU plus storage**, with a fresh pilot and no automatic deadline extension. Obtain explicit session approval before provisioning. A100 is a separate hardware cohort. The runtime probe must accept A100 80GB, check BF16/SDPA/imports, and preserve exact package pins.

Vista scheduler tests (no jobs submitted), November 8 about 9:24 p.m. Central: a one-node 4–5-hour `gh` job was predicted to start November 13 around 8:11 a.m. Central, about 4 days 11 hours away. A one-hour `gh-dev` pilot was predicted for November 9 around 12:02 a.m. Central. The development partition's published two-hour maximum does not fit a single full study. These are changing estimates; a Vista run also requires a passing corrected platform-specific pilot. Do not claim measured GH200/H100 parity.

## Task inventory

Source links and exact frozen hashes are in [tasks.json](tasks.json); [study.json](study.json) records the selection and pilot assignment. Depth is required-estimate / potential; recursive potential is unbounded. Counts are reachable schema sites, not necessarily exercised sites.

| Task | Source record | Depth | Choices | Conditions | AllOf | Frozen schema / examples |
|---|---|---|---:|---:|---:|---|
| benchmark-stress-10 | [azure-iot-edge-deployment-2](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/JsonSchemaStore/test-00000-of-00001.parquet) | 7 / 8 | 1 | 0 | 0 | [schema](schemas/benchmark-stress-10.schema.json) · [examples](examples/benchmark-stress-10.examples.json) |
| benchmark-stress-25 | [tokenlist](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/JsonSchemaStore/test-00000-of-00001.parquet) | 3 / 6 | 5 | 0 | 0 | [schema](schemas/benchmark-stress-25.schema.json) · [examples](examples/benchmark-stress-25.examples.json) |
| benchmark-stress-26 | [o61781](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_hard/test-00000-of-00001.parquet) | 3 / 6 | 1 | 0 | 0 | [schema](schemas/benchmark-stress-26.schema.json) · [examples](examples/benchmark-stress-26.examples.json) |
| benchmark-stress-27 | [o48094](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_hard/test-00000-of-00001.parquet) | 3 / 10 | 1 | 0 | 0 | [schema](schemas/benchmark-stress-27.schema.json) · [examples](examples/benchmark-stress-27.examples.json) |
| benchmark-stress-28 | [o89743](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_hard/test-00000-of-00001.parquet) | 3 / 5 | 2 | 0 | 0 | [schema](schemas/benchmark-stress-28.schema.json) · [examples](examples/benchmark-stress-28.examples.json) |
| benchmark-stress-29 | [o76577](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_hard/test-00000-of-00001.parquet) | 4 / 7 | 3 | 0 | 0 | [schema](schemas/benchmark-stress-29.schema.json) · [examples](examples/benchmark-stress-29.examples.json) |
| benchmark-stress-30 | [o61027](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_hard/test-00000-of-00001.parquet) | 4 / 5 | 6 | 0 | 0 | [schema](schemas/benchmark-stress-30.schema.json) · [examples](examples/benchmark-stress-30.examples.json) |
| benchmark-stress-31 | [o40454](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_hard/test-00000-of-00001.parquet) | 4 / 6 | 2 | 0 | 0 | [schema](schemas/benchmark-stress-31.schema.json) · [examples](examples/benchmark-stress-31.examples.json) |
| benchmark-stress-32 | [o78739](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_medium/test-00000-of-00001.parquet) | 4 / 7 | 2 | 0 | 0 | [schema](schemas/benchmark-stress-32.schema.json) · [examples](examples/benchmark-stress-32.examples.json) |
| benchmark-stress-33 | [o21226](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_hard/test-00000-of-00001.parquet) | 3 / 7 | 6 | 0 | 0 | [schema](schemas/benchmark-stress-33.schema.json) · [examples](examples/benchmark-stress-33.examples.json) |
| benchmark-stress-34 | [o21439](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Github_hard/test-00000-of-00001.parquet) | 3 / 4 | 4 | 0 | 0 | [schema](schemas/benchmark-stress-34.schema.json) · [examples](examples/benchmark-stress-34.examples.json) |
| benchmark-stress-35 | [sp_352_Normalized](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/Snowplow/test-00000-of-00001.parquet) | 4 / 5 | 1 | 0 | 0 | [schema](schemas/benchmark-stress-35.schema.json) · [examples](examples/benchmark-stress-35.examples.json) |
| benchmark-stress-12 | [domstolene_esas-kontrakt_domsavgjoerelse.schema.json](https://drive.google.com/uc?export=download&id=1peHq_avsxip8HMflzrAZ8xAjYWsgrYS5) | 8 / 9 | 3 | 0 | 0 | [schema](schemas/benchmark-stress-12.schema.json) · [examples](examples/benchmark-stress-12.examples.json) |
| benchmark-stress-20 | [openharmony_sensors_miscdevice_he_v2_schema.json](https://drive.google.com/uc?export=download&id=14r5F_qpPPTYbVzOX7fAlVBjiLEZOrjp0) | 6 / 8 | 0 | 1 | 0 | [schema](schemas/benchmark-stress-20.schema.json) · [examples](examples/benchmark-stress-20.examples.json) |
| benchmark-stress-36 | [easy5g_message_MenuJsonSchema.json](https://drive.google.com/uc?export=download&id=1tIIAq3uiKHK7fdkM9uW_qV0woFaFiyRb) | 4 / 14 | 10 | 0 | 2 | [schema](schemas/benchmark-stress-36.schema.json) · [examples](examples/benchmark-stress-36.examples.json) |
| benchmark-stress-37 | [frictionlessdata_datapackage-r_tableschema.json](https://drive.google.com/uc?export=download&id=1IalXvUXIp51wHHZCitvZKcqWmPQKbBc_) | 3 / 5 | 16 | 0 | 0 | [schema](schemas/benchmark-stress-37.schema.json) · [examples](examples/benchmark-stress-37.examples.json) |
| benchmark-stress-38 | [hijaaack_JB.TcHmiSimpleDoubleRangeSlider_TchmiConfig.Schema.json](https://drive.google.com/uc?export=download&id=1bN6SSn9o1E__cWXZU2Lr_vriGR50UK3N) | 3 / unbounded | 7 | 0 | 0 | [schema](schemas/benchmark-stress-38.schema.json) · [examples](examples/benchmark-stress-38.examples.json) |
| benchmark-stress-39 | [mibig-secmet_mibig-json_schema.json](https://drive.google.com/uc?export=download&id=1qQxO217kKh6L8Z396w72Czw6kfCweCne) | 3 / 10 | 2 | 4 | 2 | [schema](schemas/benchmark-stress-39.schema.json) · [examples](examples/benchmark-stress-39.examples.json) |
| benchmark-stress-40 | [NVIDIA-AI-Blueprints_vulnerability-analysis_config.schema.json](https://drive.google.com/uc?export=download&id=1FDZZ0XZOuOeAzcHXoTo4wW0o99390P8I) | 4 / 7 | 48 | 0 | 2 | [schema](schemas/benchmark-stress-40.schema.json) · [examples](examples/benchmark-stress-40.examples.json) |
| benchmark-stress-41 | [Open-Attestation_schemata_schema.json](https://drive.google.com/uc?export=download&id=1Y0sM4ALwVWtu2FkK1lFruSHFshQ9RFce) | 3 / 4 | 3 | 0 | 0 | [schema](schemas/benchmark-stress-41.schema.json) · [examples](examples/benchmark-stress-41.examples.json) |
| benchmark-stress-42 | [parmvir-grewal-s_mosaic_ingest-validation-schema.json](https://drive.google.com/uc?export=download&id=1jOSB_LmeLRYzE3e2aSbWxxX5LlOW2XlK) | 3 / 7 | 1 | 5 | 1 | [schema](schemas/benchmark-stress-42.schema.json) · [examples](examples/benchmark-stress-42.examples.json) |
| benchmark-stress-43 | [SwissOpenEM_Ingestor_oscem_schemas.schema.json](https://drive.google.com/uc?export=download&id=1oKHpgG6n2Dc92SJituCv_nZhb4RfjQIc) | 3 / 5 | 29 | 0 | 0 | [schema](schemas/benchmark-stress-43.schema.json) · [examples](examples/benchmark-stress-43.examples.json) |
| benchmark-stress-44 | [usnistgov_NetSimulyzer_schema.json](https://drive.google.com/uc?export=download&id=1XT8cQpFgkR5axpdCH5vLGEdnlKBbnx80) | 3 / 6 | 0 | 18 | 3 | [schema](schemas/benchmark-stress-44.schema.json) · [examples](examples/benchmark-stress-44.examples.json) |
| benchmark-stress-45 | [varfish-org_clinvar-this_summary_response_schema.json](https://drive.google.com/uc?export=download&id=1lYS3P6x4sSeDDiZtH0GTGQCsQdLHDyRx) | 4 / 8 | 1 | 0 | 0 | [schema](schemas/benchmark-stress-45.schema.json) · [examples](examples/benchmark-stress-45.examples.json) |


## Alternative RunPod launch path (not used; requires session approval)

The RunPod driver accepts an explicit spec directory, keeps the original three-schema default intact, and gates full execution on the exact selected spec and pilot grid. Full sizing scales with 384/16 cells rather than the old 48/16 ratio. The GPU runtime contract accepts A100/H100 with at least 80GB-class memory, checks BF16 and SDPA, and retains the same package pins. Each raw cell records peak allocated/reserved CUDA memory. Automatic Mac analysis/website publication and sync-before-stop remain active.

After provisioning through the maintained guard under the approved absolute session deadline:

```sh
.venv-grammar/bin/python -m benchmarking.grammar_headroom.schema_stress_runpod --spec-root experiments/specs/20261108__schema_stress_24 --deadline <approved-stop-unix> --pilot-only
```

After verified local pilot review, use the same spec/deadline plus `--pilot-dir experiments/results/<pilot-run>` to run only the 384-cell full stage. If its conservative estimate exceeds remaining approved time, the gate blocks full execution; do not extend billing automatically. Stop promptly if the pilot cannot support an authorized full run.

Additional Vista test-only estimates at about 9:40 p.m. Central predicted a November 9 12:39 a.m. start for both one and four `gh-dev` nodes at two hours. Four model-parallel nodes could potentially finish generation in roughly 1–2 hours after starting, but this needs new sharding/merge orchestration and a platform pilot; the current runner is sequential. Therefore the four-day `gh` wait does not describe every possible Vista strategy. No GPU jobs were submitted by these scheduler tests.

## Authorized parallel Vista execution

The user selected parallel task splitting on Vista after reviewing the development-queue option. Use one `gh-dev` job with four GH200 nodes and one worker per node (four workers within one job, respecting the single-running-job limit). The pilot uses the existing 16-cell pilot grid, balanced one model/task group per worker. Full workers split whole tasks using a deterministic balance of reachable node/condition/choice counts, with equal task-count caps; each assigned task keeps all models and four configurations together. Every worker writes a separate raw directory. The coordinator verifies matching protocol/spec/budgets and an exact disjoint union of planned attempt IDs before assembling a canonical run; no output is regenerated to repair a failed answer.

Run pilot -> pull/inventory verification and analysis on Mac -> size full batches from measured per-cell pilot times -> full batches -> pull/verify -> final combined website report. Full batches must fit the two-hour job ceiling, including model loading/finalization margin; reduce the number of tasks per batch if the conservative estimate is too large. Completed batches remain independent and immutable. The last full job assembles the batches into a 384-cell canonical run on Vista before retrieval. No GPUs are provisioned on RunPod. The existing published image is reused; no image build/publish is performed. Announce node count, partition and runtime before each submission and report its job ID.


Implementation: `benchmarking.grammar_headroom.schema_stress_parallel` handles the full Mac/Vista lifecycle. `schema_stress_merge` rejects missing/duplicate cells and mismatched protocols, and preserves raw answer bytes. Full batch sizing uses total measured pilot cell time divided across four nodes, with 50% complexity allowance and 15 minutes overhead; task count shrinks in multiples of four to remain within two hours. This is a runtime estimate, not a termination guarantee. Partial/failed workers are preserved for diagnosis and never counted as a complete study. Combined run timestamps can span queue waits between jobs; use per-cell timings for GPU-work comparisons.

Run the authorized pipeline from the Mac:

```sh
.venv-grammar/bin/python -m benchmarking.grammar_headroom.schema_stress_parallel
```

A verified parallel pilot can be resumed with `--pilot-dir experiments/results/<pilot-run>` without repeating its pilot samples. Static checks cover exact disjoint task assignment and rejection of missing/overlapping worker unions, and check copied raw bytes remain unchanged.

### Parallel execution started

Pilot job **1131325**, run `20261109T054331Z__schema_stress_pilot`, was submitted November 8 at 11:43 p.m. Central: four GH200 nodes, `gh-dev`, 60-minute limit. At 11:44 p.m., Slurm predicted November 9 at 1:30 a.m.; this estimate is not a reservation. Pipeline ledger: `experiments/results/20261109T054324Z__schema_stress_parallel_pipeline.jsonl`. The first submission stopped before allocation because the transfer allowlist omitted the new launcher; that was corrected and remote script/manifest hashes are now checked before submission. No GPU work ran in that failed submission.


### Verified parallel pilot and full launch

Pilot 1131325 started November 9 at **1:33:29 a.m. Central**, after **1h49m58s** waiting, and completed at **1:43:16 a.m.** (9m47s allocation runtime, four GH200 120GB GPUs). All four runtime contracts passed, and 16 records merged without duplicate/missing cells. Inventory and independent scoring passed on the Mac. Summed cell runtime was 21.9 minutes; peak allocated CUDA memory across pilot cases was 48.7 GiB. These are pilot observations, not a guarantee for all full cases or another GPU architecture.

Outcomes: 3 valid, 3 schema errors, 3 filler-control failures, 5 unsupported-schema outcomes, 2 incomplete. See [pilot website](http://127.0.0.1:8771/?v=5#study=20261109T054331Z__schema_stress_pilot) and [attempt CSV](../../results/20261109T054331Z__schema_stress_pilot/analysis/attempts.csv). The figure and an individual failure page were checked in the browser; raw answer bytes and exact call contexts remain available.

The NVIDIA case exposes a **constructor limitation**, not evidence that the model cannot pick a provider: its service branches have optional `_type` constants (`nemo`, `openai`, `nvfoundation`). The required-only constructor emits `service: {}`, which satisfies all three alternatives and violates parent `oneOf`. The organic Qwen3-14B output includes `_type: nemo` and passes. Keeping only required keys therefore removes information needed to separate branches. The full study retains the frozen constructor to measure this limitation; do not present its score as an off-the-shelf template system or a general constrained-decoding failure. [Masked-filler failure](http://127.0.0.1:8771/?v=5#study=20261109T054331Z__schema_stress_pilot&attempt=224a685a252a22ed0c8b077a).

The recursive TwinCAT local masked filler also encounters an unsupported regex backreference, distinct from a model error. The NetSimulyzer filler hits the aggregate token cap. Both remain separately labeled. There were no runtime/compiler failures in the pilot.

The measured sizing rule chose **two 12-task full batches**, four nodes each, with **120-minute maximum per job**. First full job **1131440**, run `20261109T074645Z__schema_stress_full`, was submitted at 1:46:46 a.m. Central after verified local analysis/website publication. It requests the first 12 task IDs in the frozen manifest (192 cells). The second job will carry the remaining 12 and assemble the 384-cell canonical result. Slurm estimates are changing; at submission the first full start was predicted near 2:28 a.m. Central.

### First full-batch assembly recovery (no model reruns)

Job 1131440's generation step completed all 192 cells successfully (52m03s job runtime; its `srun` step exited 0). The overall job exited 1 during the second assembly validation. Diagnosis on the Mac showed one invalid iAgree output had the same verdict and identical complete diagnostics, but the `additionalProperties` schema validator enumerated its errors in Python hash/set order. Direct list equality therefore failed across fresh processes. With five explicit hash seeds, the old comparison passed three times and failed twice; all diagnostic multisets and verdicts were equal. The checker now compares diagnostic multisets, retaining exact messages, paths, keywords and duplicate counts. Missing/changed diagnostics still fail tests; no classification or generated answer is repaired.

The intact GPU-side batch directory was inventoried (198 files), copied to `/tmp/schema-stress-assembly-debug/20261109T074645Z__schema_stress_full`, and verified on the Mac. All five repeat checks now pass for all 192 records. Outcomes are 90 valid, 24 schema errors, 37 filler-control failures, 28 unsupported, 13 incomplete. The original failed canonical wrapper directory remains preserved under `experiments/results/20261109T074645Z__schema_stress_full`; it is not published as a valid study.

Inference hashes remain exact for `run_schema_stress.py`, `schema_stress_model.py` and `schema_stress_protocol.py`. The pure orchestration/assembly files join the pre-existing administrative-hash exception: their historical hashes remain recorded per source, and the assembler records its current code/checker hashes separately. No model generation code, prompts, schema, budgets or model revisions changed. Cross-batch checks still enforce matching platform/GPU, packages, settings, schema hash, budgets, inference hashes and an exact disjoint cell union.

Resume uses the verified pilot plus `--completed-batch-dir <verified-complete-batch>`. It checks the complete expected batch grid, rejects overlap, verifies the remote/local inventory bytes agree, and schedules only task IDs absent from completed batches. The final GPU job assembles those original 192 raw answers with the remaining 192; the first batch is not regenerated. The latest canonical manifest identifies its actual assembly job and retains all source generation job IDs, including the first job's postprocessing failure.

### Completed 24-schema results

Final job **1131535** generated the remaining 192 attempts and assembled the complete 384-cell run. It exited `COMPLETED / 0:0`. The Mac verified and analyzed the run at **4:27:58 a.m. Central on November 9**; website registration finished at **4:28:04 a.m.** All grid, inventory, token-budget, reasoning-boundary and scoring checks passed. Every stored schema equals its frozen source file, and the first batch's 192 raw `final.json` files are byte-for-byte unchanged in the combined run. There were no runtime/compiler failures; unsupported schema features are measured coverage outcomes, not runtime exceptions. No model answer was retried or repaired.

[Website](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full) · [CSV with individual result links and depth columns](../../results/20261109T091632Z__schema_stress_full/analysis/attempts.csv) · [figure](../../results/20261109T091632Z__schema_stress_full/analysis/performance.png) · [PDF](../../results/20261109T091632Z__schema_stress_full/analysis/performance.pdf) · [counts and depth breakdown](../../results/20261109T091632Z__schema_stress_full/analysis/summary.json) · [validation](../../results/20261109T091632Z__schema_stress_full/analysis/validation.json).

Each configuration has 96 planned cells, with reasoning on throughout:

| Configuration | Valid | Schema error | Incomplete | Filler-control failure | Unsupported |
|---|---:|---:|---:|---:|---:|
| Organic, no masks | 48 | 41 | 7 | 0 | 0 |
| Organic, strict whole-schema masks | 22 | 0 | 6 | 0 | 68 |
| Harness filler, no masks | 16 | 5 | 7 | 68 | 0 |
| Harness filler, local masks | 78 | 7 | 10 | 0 | 1 |
| Total | 164 | 53 | 30 | 68 | 69 |

No escape-value errors were observed under this study's taxonomy. Four organic schema-error cases are JSON parse failures; the other 49 schema-error cases parse as JSON but fail the schema. Scores measure any valid instance, not answer semantics. These are selected-suite, single-attempt measurements, not a broad model ranking.

**Whole-schema masks:** all 22 completed outputs passed, but strict llguidance 1.9.1 supported only 7/24 schemas (28/96 cells), and six supported attempts did not finish. The 17 rejected schemas first encountered unsupported `oneOf` (10 schemas), conditionals (4), `uniqueItems` (1), `propertyNames` (1), or a regex backreference (1). These are this pinned engine's strict-mode coverage limits; approximation was disabled. Do not infer a universal limitation of constrained decoding, or compare 22/22 completed outputs against methods with a different supported task set as a causal accuracy gain.

**Local masked filler:** its seven schema failures occur on NVIDIA (all four models) and NetSimulyzer (Qwen3-14B and both Mistrals). The NVIDIA constructor omits optional discriminator constants, allowing multiple `oneOf` alternatives to match. In NetSimulyzer, absent optional `type` makes several `if: {properties: ...}` tests true under JSON Schema; our constructor defers these tests while constructing child slots and supplies empty local constraints. Consequently, a locally accepted value can violate a conditional constraint in the finished document. These are limitations of this custom decomposition, not evidence that local masks enforce the complete parent schema. Examples: [NVIDIA overlapping alternatives](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full&attempt=224a685a252a22ed0c8b077a), [NetSimulyzer missing conditional `y-axis.values`](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full&attempt=c8afd60925d1b62c2784967c), [NetSimulyzer object accepted in a subsequently constrained string slot](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full&attempt=9868c8e0fab5d9cbf75ac25e). The frozen method was retained; there was no tuning or repair after pilot failures.

The unmasked filler has 68 control failures, where a branch/length/value response violates the requested control format or bounds. Its low pass rate therefore also measures the typed-value chat interface, rather than proving that supplying a template generally harms model capability. Individual raw prompts, reasoning, decisions and generation calls are accessible on each result page. The final figure, a failure page, served artifacts and exact raw contexts from both source batches were checked on the Mac.

### Measured Vista timing

All times below are Central, November 9, except the pilot submission on November 8. Each job allocated four GH200 120GB nodes in `gh-dev`.

| Stage / job | Submitted | Started | Ended | Queue wait | Allocation runtime |
|---|---|---|---|---|---|
| Pilot / 1131325 | Nov 8 23:43:31 | 01:33:29 | 01:43:16 | 1h49m58s | 9m47s |
| First 192 / 1131440 | 01:46:46 | 02:00:11 | 02:52:14 | 13m25s | 52m03s |
| Remaining 192 + assembly / 1131535 | 03:16:33 | 03:21:57 | 04:24:20 | 5m24s | 1h02m23s |

Full-batch allocation runtimes total **1h54m26s**, plus **18m49s** of full-job queue waiting and the documented postprocessing recovery between batches. Pilot submission to verified website publication took **4h44m33s**, including its long initial queue wait, recovery and transfers. Total allocated time including pilot was **8.28 node-hours** across four-node jobs; this is not summed per-cell inference time. The final Slurm job and all study allocations have ended. No measured RunPod/A100 comparison was performed.

### Paired comparisons and interpretation

Valid first attempts per model, out of 24 in every column:

| Model | Organic, no masks | Whole-schema masks | Filler, no masks | Filler, local masks |
|---|---:|---:|---:|---:|
| Qwen3-8B | 15 | 7 | 0 | 17 |
| Qwen3-14B | 14 | 5 | 8 | 20 |
| Mistral-7B | 2 | 4 | 1 | 20 |
| Mistral-Small-24B | 17 | 6 | 7 | 21 |

The whole-schema column includes 17 unsupported cases per model; its low all-suite pass count is primarily an engine-coverage result. Restricting all methods to the **same seven supported schemas** gives 28 model/task pairs: organic/no masks **14 valid, 11 schema errors, 3 incomplete**; whole-schema masks **22 valid, 0 schema errors, 6 incomplete**; masked filler **26 valid, 0 schema errors, 2 incomplete**. Whole-schema masks turn nine baseline failures into passes and one baseline pass into noncompletion. This supports masking's usefulness on its supported subset, while showing that legal-prefix enforcement does not guarantee termination within the fixed budget. It does not establish that masks caused every noncompletion.

Across all 96 model/task pairs, the masked filler changes **38 organic failures into passes**, preserves 40 passes, loses 8 passes, and leaves 10 failures. The eight regressions are three constructor schema errors and five token-limit outcomes. Every one of the unmasked filler's 16 passes remains a pass with local masks; another 62 cases become valid. The 68 unmasked control failures divide into **32 unparseable decisions, 27 invalid branch indices and 9 invalid array lengths**. Those last two labels include responses of the wrong JSON type, not just out-of-range integers. For example, [Qwen3-14B returns a full token-list object when asked for branch index 0 or 1](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full&attempt=d5469903b07fa3d9ee0ed2e2); [Mistral-24B returns an unquoted string for a JSON string slot](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full&attempt=6ecc75f379080ad05899b622). Thus this interface needs deterministic enforcement even when the requested decision is small.

The three depth-6/7/8 schemas yield **4/12 organic passes versus 11/12 masked-filler passes**, with one filler noncompletion and no filler schema errors. Individually: Azure **1/4 -> 4/4**, court **0/4 -> 3/4**, haptic **3/4 -> 4/4**. Only three distinct deep schemas were tested, so this does not establish a general depth trend. Masked filling passes all four models on 15/24 schemas, compared with 2/24 for unconstrained generation. Its schema-invalid completed outputs occur only on NVIDIA and NetSimulyzer, despite those schemas having required-depth estimates 4 and 3. This points toward constraint interaction and sound decomposition, rather than depth alone, as the unresolved issue in this implementation.

Organic errors are mostly substantive schema violations: 37/41 parse as JSON; only four are parse failures. Overlapping case counts include missing required fields (14 cases), `oneOf` violations (13), regex failures (11), forbidden extra properties (11), and wrong types (10). For example, [Qwen3-14B replaces the literal Azure key `properties.desired` with a nested `properties` object](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full&attempt=38aeaa8f5a54340500c65a3c); [the matched masked-filler attempt passes](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full&attempt=5f21d81ce20681b871b4b843). Diagnostic counts above count cases containing a keyword, not every repeated nested error.

All 30 noncompletions hit token limits: three occur before the reasoning/final boundary, all for Qwen3-8B on the same Recommended Sequence task; 27 exhaust the final/control budget. These are not observed malformed completed documents, nor proof that a longer budget would necessarily succeed. No reasoning-off condition or semantic-answer oracle was included, and each model/task/configuration has only one greedy attempt. The study therefore cannot measure reasoning's causal benefit, answer-quality degradation from masks, stochastic reliability, or general SOTA performance.

The focused next investigation is **sound schema decomposition**: preserve sibling-branch exclusion and conditional constraints while constructing holes, using the NVIDIA and NetSimulyzer cases as regression examples. This study exposes bugs/limitations in our prototype, rather than proving those problems are unsolved in all existing systems. Separately compare strict engine coverage on the 17 rejected schemas, and examine noncompletion without silently relaxing correctness or adding answer retries. Any corrected constructor or new decoder needs a separately labeled cohort; retain this run unchanged.

### Existing-library coverage audit (CPU only; November 9)
This audit concerns the frozen schemas, not a new model run. [Machine-readable report and rewritten schemas](../../results/20261109T091632Z__schema_stress_full/analysis/coverage_audit/audit.json) preserve the original inputs and measurements.
Upstream Guidance `guidance.json` currently sets `coerce_one_of=True` even when `lenient=False`. Reproducing that compiler setting with llguidance 1.9.1 accepts 17/24 schemas, versus 7/24 under the strict options used in our study. Acceptance under coercion does not establish semantic equivalence: exactly-one alternatives may be weakened to at-least-one. Do not call the wrapper a 17-schema exact implementation.
Five additional schemas have simple, constraint-preserving re-expressions that compile with coercion disabled: court (12), queue (26), Snowplow (35), TwinCAT (38), and Open Attestation (41). The three presence-exclusive choices become closed alternatives that explicitly exclude the opposite key; TwinCAT expands its finite backreference; Open Attestation inlines a local reference. All 23 saved valid/invalid examples across those five retain their verdicts. This is not exhaustive equivalence testing, proof of engine soundness, or a new generation pass rate. The format annotations remain nonasserting, as in the original study.
Jsonformer source dispatch handles predefined objects, homogeneous arrays, number/boolean/string values, not the complete constraint vocabulary of any of these 24 stress schemas. None is established as fully enforced by its built-in implementation; this does not mean it could never happen to produce a valid instance. It also fills optional properties, caps array/string lengths, and retries failed numeric generation, which prevents claiming preservation of all allowed instances simply by dropping unsupported constraints.
LMQL and Guidance template programs can express fixed fragments, choices, loops and user-defined state. LMQL exposes custom value, next-token and finality checks. These are tools for programming the missing semantics, not evidence that a complete translator or per-schema program exists. No such 24-schema programs were executed. WGrammar is assessed from its paper: operators/regex templates, not a documented complete JSON Schema frontend; the advertised repository URL returned 404 during this audit. SGLang jump-forward skips text forced by its grammar but inherits the grammar converter's correctness/coverage.
| Task | Schema | Original strict compilation | Re-expression checked |
|---|---|---|---|
| benchmark-stress-10 | Azure Edge deployment | accepted | not needed |
| benchmark-stress-25 | Uniswap Token List | propertyNames | not yet implemented/verified; not declared impossible |
| benchmark-stress-26 | Content Queue Config Schema | oneOf | Replace timezone/region presence XOR with two closed-object branches, each excluding the other key. |
| benchmark-stress-27 | Root iAgree schema. | accepted | not needed |
| benchmark-stress-28 | o89743 | accepted | not needed |
| benchmark-stress-29 | o76577 | oneOf | not yet implemented/verified; not declared impossible |
| benchmark-stress-30 | JSON schema for CacheManager configuration files | oneOf | not yet implemented/verified; not declared impossible |
| benchmark-stress-31 | o40454 | oneOf | not yet implemented/verified; not declared impossible |
| benchmark-stress-32 | Recommended Sequence | oneOf | not yet implemented/verified; not declared impossible |
| benchmark-stress-33 | o21226 | accepted | not needed |
| benchmark-stress-34 | o21439 | accepted | not needed |
| benchmark-stress-35 | sp_352_Normalized | oneOf | Replace pojo/json presence XOR with two closed-object branches, each excluding the other key. |
| benchmark-stress-12 | Norwegian court decision | oneOf | Replace lengde/ubestemtTid presence XOR with two closed-object branches, each excluding the other key. |
| benchmark-stress-20 | OpenHarmony haptic events | conditionals | not yet implemented/verified; not declared impossible |
| benchmark-stress-36 | Root Object | oneOf | not yet implemented/verified; not declared impossible |
| benchmark-stress-37 | Table Schema | uniqueItems | not yet implemented/verified; not declared impossible |
| benchmark-stress-38 | hijaaack_JB.TcHmiSimpleDoubleRangeSlider_TchmiConfig.Schema.json | backreference | Expand finite regex capture into nine alternatives with matching opening and closing markers. |
| benchmark-stress-39 | MIBiG Submission form | conditionals | not yet implemented/verified; not declared impossible |
| benchmark-stress-40 | RunConfig | oneOf | not yet implemented/verified; not declared impossible |
| benchmark-stress-41 | Open Attestation Schema 3.0 | oneOf | Inline issuer reference within the object/string oneOf; preserve all original issuer constraints. |
| benchmark-stress-42 | The root schema | conditionals | not yet implemented/verified; not declared impossible |
| benchmark-stress-43 | oscem-schemas | accepted | not needed |
| benchmark-stress-44 | usnistgov_NetSimulyzer_schema.json | conditionals | not yet implemented/verified; not declared impossible |
| benchmark-stress-45 | varfish-org_clinvar-this_summary_response_schema.json | accepted | not needed |

A semantics-preserving alternative representation may change serialization order, but may not erase constraints or exclude otherwise valid data values. Picking one known valid example is not a full schema implementation. Proving branch disjointness, finite pattern expansion, reference inlining, and explicit exclusion of opposing keys are concrete useful transformations. Arbitrary-value uniqueness needs runtime equality state; a fixed CFG/template alone does not supply it.
