# First-attempt JSON Schema conformance: benchmark-derived stress suite

Prepared 2026-11-08. **3 retained schemas: 1 JSONSchemaBench + 2 SchemaBench Complex.** All 3 have an independently validated example and reject `{}`, `[]`, `null`, `""`, `0`, and `false`. There are 11 validated negative examples. The 21 weaker cases and their example files were deleted from the active suite. Execution status and job/pod IDs are recorded in the pipeline ledgers under `experiments/results/*__schema_stress*pipeline.jsonl`.

## Question and scope

Can an open model produce a conforming JSON instance on its first attempt, and what changes when we enable token constraints or harness-supplied structure, with reasoning on throughout?

We score schema validity, not whether the instance answers a real-world question. These are **benchmark-derived schemas with a new, common instance-generation task**, not reproductions of the benchmarks' original prompts or reported scores. The schema document is input; the model generates an instance, not another schema.

Use the same prompt in every applicable setting: “Produce one JSON instance that validates against the following schema. Any valid instance is acceptable. Return only the final instance.” Include the complete schema unchanged. Reasoning is on in every condition, using the model's supported thinking mechanism or the separately labeled scratchpad instruction below. Gold examples and negative examples are evaluator-only and must never enter model or filler inputs.

## Sources and selection

- [JSONSchemaBench official repository](https://github.com/guidance-ai/jsonschemabench), [dataset](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench): inspected 2,855 test rows across all ten source splits, pinned to dataset revision `5bd0f4640badc6f3f02df796421d21cb0ca0b141`. This is the test pool, not the combined train/test corpus. Each selected record includes its split and unique ID. Exporting a schema from its Parquet row changes formatting only; schema content is unchanged.
- [SchemaBench official repository](https://github.com/thunlp/SchemaReinforcementLearning), [public Complex test folder](https://drive.google.com/drive/folders/1DIh9-qo89iElrNSvinwMPQXA15r_68BX): 936 files listed; downloaded the 888 with listed size at most 70,000 bytes. Forty-eight larger files were not inspected. The release is mutable: selected files are frozen byte-for-byte with Drive IDs and SHA-256 hashes, downloaded November 8, 2026. We do not invent a Git revision for these Drive files.

Initial screening considered 3,743 schemas and retained 331 with reachable nesting and composition. It rejected malformed schemas, external/unresolved references, serialized size above 70,000 characters, schemas accepting a trivial value, and schemas lacking the structural criteria. The download byte cap and later serialized-character cap are different filters. [Audit counts](../experiments/specs/20261108__benchmark_schema_stress/selection_audit.json) and [complete manifest](../experiments/specs/20261108__benchmark_schema_stress/tasks.json) record provenance.

The original shortlist had 24 cases. On user review, retain only its three cases with required-depth screening estimates ≥5. Delete the other 21 schemas and their examples from this active suite; preserve their IDs and removal reasons in the selection audit. IDs remain stable rather than being renumbered. This is a strict filter of the original shortlist, not a claim that only three qualifying cases exist in the full source pools.

The retained cases have estimated required depths 6, 7 and 8. Root depth is 0; properties and array elements each add one. These estimates come from a screening heuristic, not a formally verified minimum-depth solver. Potential depth and branch counts include optional paths. Mandatory nesting is a useful stress dimension but does not by itself prove difficulty: a deterministic constructor may solve these cases. No model outcomes informed filtering, and no schema was strengthened.

## Selected tasks

“Required / potential” reports the screening estimate and reachable structural depth. “Choices / conditions” counts reachable alternative and conditional sites, not how many a generated answer necessarily exercises. Recursive schemas have unbounded potential depth. The raw files preserve source-specific annotations and unused definitions.

| ID | Task | Original benchmark record | Required / potential depth | Choices / conditions | Frozen files |
|---|---|---|---|---|---|
| 10 | Azure Edge deployment | [JSB: azure-iot-edge-deployment-2](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/5bd0f4640badc6f3f02df796421d21cb0ca0b141/JsonSchemaStore/test-00000-of-00001.parquet) | 7 / 8 | 1 / 0 | [schema](../experiments/specs/20261108__benchmark_schema_stress/schemas/benchmark-stress-10.schema.json) · [examples](../experiments/specs/20261108__benchmark_schema_stress/examples/benchmark-stress-10.examples.json) |
| 12 | Norwegian court decision | [SB Complex: domstolene_esas-kontrakt_domsavgjoerelse.schema.json](https://drive.google.com/uc?export=download&id=1peHq_avsxip8HMflzrAZ8xAjYWsgrYS5) | 8 / 9 | 3 / 0 | [schema](../experiments/specs/20261108__benchmark_schema_stress/schemas/benchmark-stress-12.schema.json) · [examples](../experiments/specs/20261108__benchmark_schema_stress/examples/benchmark-stress-12.examples.json) |
| 20 | OpenHarmony haptic events | [SB Complex: openharmony_sensors_miscdevice_he_v2_schema.json](https://drive.google.com/uc?export=download&id=14r5F_qpPPTYbVzOX7fAlVBjiLEZOrjp0) | 6 / 8 | 0 / 1 | [schema](../experiments/specs/20261108__benchmark_schema_stress/schemas/benchmark-stress-20.schema.json) · [examples](../experiments/specs/20261108__benchmark_schema_stress/examples/benchmark-stress-20.examples.json) |

Each examples file contains one **valid witness**, not the unique correct answer, plus invalid mutations with the validator keyword, schema path, instance path and diagnostic. Accept any valid output. The negative examples verify scoring; they are not model retries or inputs.

The retained tasks are Azure Edge deployment (10, estimate 7), Norwegian court decisions (12, estimate 8), and OpenHarmony haptic events (20, estimate 6). Optional rules may remain unexercised by a minimal valid answer. Treat these as a small nesting-focused study, not a broad test of every JSON Schema feature.

## Models

Reuse the four open models from our existing study, at the same revisions. This means all four existing open-model configurations, not every open model available publicly.

| Model | Pinned revision |
|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` |
| mistralai/Mistral-7B-Instruct-v0.3 | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| mistralai/Mistral-Small-24B-Instruct-2501 | `9527884be6e5616bdd54de542f9ae13384489724` |

Qwen uses its native thinking toggle where supported. Mistral uses one explicit reasoning-only chat turn ending at EOS, followed by one final-output/control turn. This prompted scratchpad is a separate operational definition, not a native reasoning switch. Qwen uses its native `</think>` boundary and organic generation continues in that response. Preserve reasoning and final output separately. Never treat an unavailable reasoning mode as “on.”

## Four settings per model and task

Reasoning is **on for all four conditions**. We deliberately do not estimate the effect of turning reasoning on/off in this study.

| Setting | Constrained decoding | Harness supplies structure |
|---|---|---|
| 1 | off | off |
| 2 | on | off |
| 3 | off | on |
| 4 | on | on |

This gives **48 planned cells: 3 tasks × 4 models × 4 settings**. Unsupported cells remain visible and are not converted to invalid model answers or silently dropped.

- **Structure off:** the model emits the complete final JSON text. With decoding on, constrain the final response against the full original schema.
- **Structure on:** the harness inserts punctuation and fixed keys. The harness supplies a canonical required-field template and omits unnecessary optional/additional properties. The model supplies values, branch choices and array lengths; it chooses extra keys only when a minProperties rule requires them. A schema alone cannot generally determine those decisions. The constructor may serialize raw string values deterministically; record model-generated tokens and the number of fixed values inserted by the harness.
- **Decoding off in a filler:** no hidden enum masking, constrained `select`, validation-driven resampling, branch correction or numerical retries. An invalid model decision fails on the first attempt. Parsing an unrecognized control response terminates that attempt; record it as a filler-control failure rather than fabricating a final JSON response.
- **Decoding on in a filler:** apply token constraints to model-controlled values/decisions. Record exactly which parent constraints are carried into each slot. Constraining slots independently does not automatically enforce whole-document `oneOf`, uniqueness, dependencies or intersections.
- **Reasoning on:** thinking is unconstrained. Apply final-output constraints only when producing the final JSON or final filler decisions. Each cell first generates one unconstrained reasoning segment. Qwen organic output continues after its native thinking boundary; Mistral organic output is requested in the next chat turn after the reasoning-only response ends at EOS. Filler decisions reuse that reasoning in subsequent non-thinking control turns; the single 4,096-token reasoning budget is not reset per slot. This is a system comparison, not an identical token interface.

The filler is a different generation interface, not merely a different prompt. Report the comparison as a system comparison: it changes which decisions the model makes and how they are serialized.

## Filler implementation and preflight

Use a custom recursive structure filler and [llguidance](https://github.com/guidance-ai/llguidance) as the shared constrained-decoding backend. The filler inserts fixed property names, punctuation and singleton constants. Model decisions select alternatives, optional/dynamic keys, array lengths and primitive values. Strict compilation uses `lenient=false` and `coerce_one_of=false`. No failed output is repaired or regenerated.

Implementation uses a small explicit Python filler with llguidance 1.9.1 directly, instead of Guidance high-level generation helpers, to keep decoding-off free of hidden constraints/retries. The environment pins transformers 4.57.1 and jsonschema 4.25.1. Require strict rejection of unsupported schema features; never silently weaken the schema. Keep original schema text and independent validation unchanged even if the compiler uses an internal representation. Record the effective dialect when `$schema` is absent, and any mismatch with the evaluator.

Before scheduling GPUs, demonstrate four execution paths (full generation and filler, each with decoding off/on), including an invalid choice in decoding-off mode, a conditional constraint and an overlapping `oneOf`. Check final-output separation for native thinking and prompted scratchpads. If a filler cannot faithfully represent a selected schema, mark the cell unsupported rather than simplifying the schema or falling back invisibly. If arbitrary-schema filler support is too broad, implement a declared subset and report its coverage.

The frozen pilot/full setting uses greedy generation. Limits: 4,096 final model tokens and, for reasoning-on, a separate 4,096-token reasoning allowance. For filler mode, aggregate model-generated tokens across calls; log call count and fixed inserted values. These limits were checked in the pilot and frozen for full execution. Track truncation separately so a token limit is not mistaken for a structural reasoning failure. Unsupported features and implementation differences must be resolved or documented before interpreting the factorial comparison.

No model feedback, retry, repair or regeneration is allowed. Offline construction of evaluator examples does not enter the generation path. A deterministic constructor that succeeds everywhere is a valid result.

## Attention and runtime

Attention recording is **disabled for pilot and full runs**, per the user's latest decision. Use Hugging Face SDPA, KV caching, batch size one and greedy generation. Save reasoning, final text, generated token IDs, slot decisions and timings, but no attention tensors. The earlier attention aggregation helper is unused in this experiment.

## Scoring and error taxonomy

Use independent `jsonschema==4.25.1`, selecting the validator from the declared dialect (library default Draft 2020-12 if absent). Check schema validity before generation. Standard format annotations are **not asserted** in this primary protocol; custom keywords and prose descriptions are not executable requirements. Any stronger format/custom-vocabulary experiment needs a separate declared checker. Backend guarantees must be interpreted against these exact evaluator semantics.

Remove an enclosing Markdown code fence, consistent with our previous adjudication. Parse one complete JSON value, reject duplicate object keys explicitly in the evaluation parser, and validate the parsed instance. Do not normalize carriage returns, alter strings, remove properties or repair malformed JSON. The duplicate-key rule is an explicit serialization policy beyond parsed-instance JSON Schema validation.

Report every planned cell's status:

1. `valid`: final JSON parses and validates.
2. `schema_error`: missing required field, wrong type, disallowed key, failed `oneOf`/`anyOf`/`allOf`, dependency/conditional violation, array/bounds/pattern/uniqueness failure, or other schema/serialization failure unrelated to escape handling. Store the exact checker keyword, instance path and schema path; non-escape JSON parse errors are a subtype here.
3. `escape_value_error`: malformed escaping or a demonstrated escape-related value error. There are no exact-copy target strings in this suite, so a different otherwise-valid string is not an error. Escaping a control character correctly is valid JSON; raw control characters in strings are not.
4. `incomplete`, `filler_control_failure`, `unsupported_schema`, `compiler_failure` or `runtime_failure`: separate operational outcomes. Do not label them schema errors without a generated final instance. Record independent schema diagnostics for incomplete output when available.

Mixed escape and schema violations take `schema_error`, per the user's prior instruction. Fences alone are ignored. Cases requiring uncertain manual escape/schema adjudication must be shown to the user. Automated validator keyword subtypes do not require subjective relabeling.

Primary metric: first-attempt valid/planned cells, with the complete status breakdown. Also show valid/generated-final cells and implementation coverage; neither replaces the all-cells result. Break out models, four settings and individual tasks. One attempt per cell is descriptive evidence, not a stable estimate of stochastic failure probabilities. No black aggregate failure bar: distinguish schema and escape errors, with operational outcomes labeled separately.

Log whole-document validation, parse failures, first and full validator diagnostics, generated final text, reasoning, latency, model tokens, fixed inserted values, compiler support and termination reason. For branch-sensitive cases, record the branch exercised by the actual output where measurable. Do not infer exercised branch coverage from the schema's total branch count.

## What this experiment can establish

It can locate concrete first-attempt failures and unsupported constructs on a frozen, varied benchmark-derived selection. It can test whether deterministic structure insertion materially changes schema validity under this protocol. It cannot estimate real-world schema prevalence, reproduce either benchmark's aggregate score, establish semantic answer quality, prove support for arbitrary JSON Schema, or establish that every optional branch works.

If even these deeply required schemas admit easy valid outputs, report that result. A follow-up with explicitly requested branches or deeper payloads would test schema-plus-request satisfaction, a changed task requiring separate labeling. Do not quietly strengthen these original schemas or select tasks based on model failures.

## Validation and execution state

Run from the repository root:

```sh
.venv-grammar/bin/python -m benchmarking.grammar_headroom.validate_benchmark_stress
```

Preparation verified 3 retained schema hashes, unchanged parsed schema content, schema meta-validation, 3 valid examples, 11 invalid examples, trivial-value rejection and recorded structural metrics. Negative examples contain validator-specific diagnostics; they do not cover every constraint. The screening depth estimator remains heuristic.

The runner, strict decoder, recursive filler, independent validator, Mac analysis, website registration and Vista orchestration are implemented. Local tests pass; GPU validation and completion must be established by the pipeline ledger and result validation reports. The earlier synthetic suite is not part of these 3 primary benchmark tasks.

## Approved automated execution workflow

Implementation and Vista pilot/full execution were explicitly authorized by the user in this chat. This supersedes the skill's older manual-submission convention. Authentication may require the user's TACC MFA; never collect passwords or MFA codes in chat.

1. Validate the frozen schemas, protocol unit tests, compilation checks and dry-run grid locally. Pilot covers all four conditions on all four models, with task assignment spanning required depth 6, 7 and 8: Qwen3-8B/haptics, Qwen3-14B/Azure, Mistral-7B/court, Mistral-24B/court (16 cells).
2. Sync the maintained source/spec files to `ravitejg@vista.tacc.utexas.edu`. Use the existing pinned Apptainer image; do not build or publish images. Install the small pinned study dependencies in a separate target directory if the image lacks them; verify actual imports and runtime versions before generation.
3. Pilot allocation: one node, `gh-dev`, one hour. Announce scope before submission and record the job ID. Emit per-model/per-case/per-generation progress and finalize the raw artifact inventory on Vista.
4. Pull the pilot directory directly into `experiments/results/`, verify hashes and all planned cells, recompute scoring locally, and inspect operational/constraint diagnostics. Schema errors are measured outcomes, not a reason to retry a cell. Missing cells, corrupted artifacts, runtime failures and missing native reasoning boundaries, non-terminating prompted reasoning and empty reasoning fail the pipeline gate.
5. If the pilot gate passes, size a one-node `gh` full allocation from observed pilot runtime with margin, announce its walltime, submit a new run ID for all 48 cells, and report the job ID. No full launch before the pilot is locally verified. Preserve every failed pilot as a separate run; implementation fixes require a fresh pilot ID.
6. Pull and verify the full run on the Mac. Analyze only locally; write summaries, charts, machine-readable status tables and per-attempt website links under that run's `analysis/` directory.
7. Register the verified, analyzed run in the existing results website automatically through the catalog's discovered `schema_stress` run manifests. The viewer must expose final output, schema diagnostics, original schema, reasoning and filler decisions. Include pilot/full provenance and operational statuses; do not invent token/attention traces for filler decisions.

The local orchestration command must enforce this ordering, keep an append-only stage/job ledger, reject reused run directories, and stop before full execution if pilot verification fails. Results artifacts must include `run_manifest.json`, raw per-cell records, validation, `artifact_inventory.json` and `SHA256SUMS`; derived analysis is kept outside the raw inventory. Document the final command and actual runtime/image paths here after implementation validation.

## Implementation and commands

From the Mac repository root, use the project environment:

```sh
# Entire authorized workflow; the full job is gated on locally verified pilot results.
.venv-grammar/bin/python -m benchmarking.grammar_headroom.schema_stress_pipeline all --partition gh-dev
```

To inspect the pilot gate before the full submission, use these two stages instead:

```sh
.venv-grammar/bin/python -m benchmarking.grammar_headroom.schema_stress_pipeline pilot
.venv-grammar/bin/python -m benchmarking.grammar_headroom.schema_stress_pipeline full --pilot-dir experiments/results/<pilot-run-name> --partition gh-dev
```

If the local monitoring process is interrupted after submission, collect the existing job without submitting another:

```sh
.venv-grammar/bin/python -m benchmarking.grammar_headroom.schema_stress_pipeline collect --job-id <id> --run-name <run-name>
```

The pipeline first runs static tests and the 16-cell dry run, syncs using `benchmarking/setup/sync_to_vista.sh`, submits `scripts/execute_schema_stress_on_vista.sh`, waits for Slurm completion, pulls the complete run without merging, verifies inventory, analyzes locally, and starts/restarts only the recognized results viewer on port 8771. It verifies that the new study is present in the website catalog. A foreign process using that port is left intact and reported.

Runtime image: `$SCRATCH/containers/kv-cache-research_vista-cu128.sif`. Repository: `$SCRATCH/kv_cache_research`. Raw results: `$SCRATCH/headroom_results/<run-name>`. Logs: `$SCRATCH/schema-stress-logs/`. Small pinned dependencies are installed without replacing torch into `$SCRATCH/schema-stress-deps-<requirements-hash>/`. No image is built/published. The experiment runtime contract requires GH200, torch 2.9.0/CUDA 12.8, transformers 4.57.1, llguidance 1.9.1 and jsonschema 4.25.1; it checks SDPA before measurement. A first-time model download is included in pilot allocation time, but excluded from the measured cell timings.

Authentication uses the reusable SSH socket `/tmp/kv-cache-vista-<uid>/master` for `ravitejg@vista.tacc.utexas.edu`. If absent, authenticate in the user's terminal; credentials never enter experiment files. Pilot is one `gh-dev` node for 60 minutes. Full is one `gh` node, sized from pilot measurement elapsed time ×3×1.35 plus 15 minutes, rounded up to 15 minutes with a 60-minute minimum. The pipeline announces allocation scope and records the returned job ID before monitoring. Queue time is not GPU measurement time.

Each cell has at most 4,096 unconstrained reasoning tokens and an aggregate 4,096 final/control tokens. In filler mode, the generated reasoning is explicitly included in control prompts because chat templates can strip earlier assistant analysis. Each raw call saves exact input IDs/text, output IDs/text and termination reason. Constructor limits (512 nodes, depth 64) are safety limits, not hidden schema constraints: exceeding them is `incomplete`. Primitive masks enforce local constraints; exact branch exclusion and other parent rules are independently checked after construction. Do not interpret this filler as a proof of arbitrary-schema soundness.

The decoder strips only `format` annotations at schema positions in its internal representation, preserving properties named `format`; all original schemas remain unchanged. Compiler coercion and leniency remain off. Strict full-schema checks found unsupported `oneOf` in the court case and unsupported `if`/`then`/`else` in the haptic case with llguidance 1.9.1. Those organic constrained cells are coverage outcomes, not failed model attempts. Filler local constraints may have different support, which is reported separately.

Mac outputs per run: `analysis/summary.json`, `attempts.csv` (one direct website link per cell), `latest.json`, validation, `performance.png` and `performance.pdf`. The existing viewer discovers only verified analyzed `schema_stress` manifests; no manual catalog edits are required per run. Each attempt shows the original schema/prompt, final output, diagnostics, reasoning, filler decisions and generation calls. Token/attention trace controls are hidden for these records rather than showing invented traces. Pilot records remain labeled pilot and require the viewer's “all attempts” scope for aggregate tables.

## Pilot calibration notes

Initial pilot job `1130475` (run `20261108T204138Z__schema_stress_pilot`) exposed an ambiguous control prompt: a filler request for an extra-key list elicited a complete JSON instance. A checksum-verified diagnostic record was copied to the Mac before inspection. This is interface calibration, not feedback/retry inside an attempt. The generic control instructions now explicitly state the required response shape, list automatically inserted required keys, distinguish extra keys from the whole object, and explain branch indices. No gold values or prior failed outputs are supplied to models. A fresh pilot is required before the full run; implementation hashes enforce that gate. Preserve the original pilot independently.

The launcher also prefetches pinned weights for later models using a network-only background task within the same allocation, overlapping first-model work. It does not load another GPU model or create another allocation. `HF_XET_HIGH_PERFORMANCE=1` is set, and the preparation log is preserved. First-time weight downloads can dominate pilot walltime; they are excluded from individual cell timings.

The initial pilot also showed Mistral-7B does not reliably honor a custom `</analysis>` delimiter. Its checksum-verified diagnostic was copied to the Mac before inspection. The corrected protocol uses EOS to end Mistral's reasoning-only turn, then requests exactly one final instance/control response. This is not a retry: the first turn is requested as analysis only, and no validator result or failed answer is fed back. Qwen retains its native boundary. Both mechanisms remain separately labeled. The pilot gate blocks the initial delimiter-based run from authorizing a full study.

The website Overview also displays each verified study's performance figure, PDF, summary data and attempt-link CSV. Its primary count is valid/all planned cells, with unsupported/incomplete/control failures explicitly shown. These whole-run reports are labeled separately from the older viewer's completed-only aggregate tables. Only whitelisted analysis artifacts from registered studies can be served.

## Queue fallback for this short study

At execution time the scheduler's regular `gh` estimate moved to November 12 while the corrected `gh-dev` pilot remained scheduled earlier. The [official Vista queue table](https://docs.tacc.utexas.edu/hpc/vista/) lists `gh-dev` with a two-hour maximum. The driver now accepts `--partition gh-dev` for the full stage as well and rejects that choice if the pilot-derived full estimate exceeds 120 minutes. Otherwise `gh` remains the full-stage default. No node is explicitly requested or excluded. All settings still use one GH200 node.

The full gate compares the task manifest and measurement implementation hashes (runner, model generation and schema/filler protocol). It records the orchestration-driver hash for provenance but allows queue/transport-only driver changes after a pilot; they do not change generation. Measurement changes still require a new pilot. The queued corrected pilot remains valid under this administrative partition option.

## RunPod fallback requested November 8

The user explicitly selected RunPod after Vista queue estimates moved substantially later. Queued Vista pilot `1130500` was canceled before allocation to prevent duplicate runs. Diagnostic Vista run `1130475` remains preserved on the Mac, with passing inventory verification and a failed reasoning-boundary gate; it is not primary study data.

The original proposal was a four-hour restart of existing H100 SXM pod `cyhk399jv10oir`. The user instead approved a **five-hour** single-H100 session at $3.99/hour ($19.95 GPU maximum plus storage). The restart failed before billing because its host had no free GPU; the maintained creation flow then provisioned equivalent pod `zhyp2m3gnxmfpf` under that same session budget. The original stopped pod/data remain intact. Keep the lifecycle guard enabled and stop after verified completion. Actual session times and the conservative deadline are recorded below.

The existing published base image is `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`. No image build/publish is needed. RunPod's explicit runtime contract pins torch 2.8.0/CUDA 12.8 and an H100, with the same transformers 4.57.1, llguidance 1.9.1, jsonschema 4.25.1, model revisions, budgets, greedy decoding, schemas and four settings. RunPod is a separate platform cohort; do not pool it with Vista diagnostics. Actual versions/GPU are checked before measurement and recorded in raw provenance.

After approving and starting the session through `scripts/runpod_idle_guard.sh --start`, run from the Mac:

```sh
.venv-grammar/bin/python -m benchmarking.grammar_headroom.schema_stress_runpod --deadline <approved-session-end-unix-seconds>
```

This command never creates or resumes a pod. It resolves the existing guarded SSH endpoint, runs static checks, syncs code, executes `scripts/execute_schema_stress_on_runpod.sh` for the pilot, pulls and verifies artifacts, analyzes/publishes locally, gates the full study on that pilot and unchanged measurement code, then performs the full run and repeats sync/verification/local analysis/website registration. It stops the pod through the maintained guard after successful completion. If the pilot fails or the projected full run exceeds the approved session time remaining, it stops the workflow without extending billing or launching full; the active guard/session deadline remain the protection until the operator resolves/stops the session.

Models/venv live under `/workspace/hf_home` and `/workspace/schema-stress-env`. Raw runs go to `/workspace/headroom_results/<run-name>`, which is already watched/synced by the configured lifecycle guard. The Mac still receives raw runs directly under `experiments/results/`, and all charts and analysis are generated only after verified pull. Exact raw generation code and task hashes remain the full-run gate; platform-specific orchestration changes are provenance, not generation changes.

### Approved RunPod session

The user approved **five hours**, superseding the proposed four-hour cap: existing H100 SXM pod `cyhk399jv10oir`, $3.99/hour, maximum $19.95 GPU cost plus storage. Start uses `RUNPOD_MAX_SESSION_SECONDS=18000` through the maintained guard, whose saved absolute deadline is also passed to the study runner. The inactivity guard remains enabled; stop after verified completion, without waiting for the five-hour maximum.

Existing pod restart failed before billing because its host had no free GPU. Under the same approved single-GPU session budget, the maintained creation flow provisioned equivalent H100 SXM pod `zhyp2m3gnxmfpf` at the verified $3.99/hour. The original stopped pod and its data remain intact. New billing began November 8 at 3:44:52 p.m. Central; the five-hour ceiling is 8:44:52 p.m. Central. The maintained guard's stop deadline is set six minutes earlier (8:38:52 p.m.) to leave margin for its five-minute polling interval; the runner receives that same conservative deadline. No guard is disabled.

The new pod's runtime probe reports the base image's exact torch build as `2.8.0.dev20250319+cu128` (not the stable 2.8.0 release). The runtime contract now pins that exact published-image build and records it in every manifest. The initial RunPod preflight stopped before model generation because the schema-metrics module imported a plotting module eagerly; plotting imports are now confined to its Mac analysis entrypoint, preserving validation without installing a plotting stack on the GPU host. The next pilot uses a fresh run ID.

## Required-template correction after verified prototype pilot

RunPod pilot `20261108T220238Z__schema_stress_pilot` finished with all 16 records and passing raw-inventory/measurement validation. Its Mac review found 3 valid results, 3 schema errors, 3 unsupported full-schema compiler cases and 7 filler-control failures. Several control failures came from the prototype asking for arbitrary extra-key lists even when all necessary field names were already known. Conjunction handling also treated one permissive conjunct as overriding another conjunct's closed-object rule. These are harness design/constraint-translation issues and must not be presented as failures of the original JSON schemas alone. Preserve this prototype pilot; it does not authorize the revised full run.

The revised structure-on method uses a **canonical required-field template**: omit optional/additional fields unless a conditional or property-count constraint makes them necessary. Conditions still add newly required fields as discriminator values become known. Models still choose schema alternatives, array lengths and primitive values; fixed keys/punctuation/singleton values come from the harness. If minProperties requires additional names, the controller's finite declared-key choices respect every conjunct's additionalProperties restrictions. No model value is repaired, reselected or retried. This is a generic constructor rule, not per-task answer injection; original schemas, models, budgets and four conditions are unchanged.

The full gate requires a new pilot with the revised measurement hashes. Use `--pilot-only` on the RunPod driver for a review boundary, then `--pilot-dir experiments/results/<verified-run>` to resume only the full stage without repeating pilot samples. A resumed full stage must match the pilot's RunPod platform, pod ID, schemas and measurement code. These controls retain the original approved session deadline and do not restart/extend billing.

The implemented filler is a **typed-value chat interface**: each model request returns one JSON value/branch/length while Python assembles the document. It is not direct token-prefix infilling inside a prewritten JSON response, and is not an off-the-shelf Guidance/Jsonformer benchmark. Consequently filler-control failures measure that interface as well as generation ability; they cannot be interpreted as original-schema violations or as a general result about every template-filling method. The website exposes unfinished partial documents separately from final answers and explains compiler-support versus filler-control outcomes.

## Verified canonical-template pilot and full execution

Canonical-template pilot `20261108T222515Z__schema_stress_pilot` completed all 16 cells on the approved H100. The complete raw inventory was pulled and verified on the Mac; every integrity/measurement check passed. Outcomes: 7 valid, 3 schema errors, 3 filler-control failures, 3 unsupported full-schema compiler cases. The structure-plus-local-masking setting passed all four pilot cells. These are different tasks across models, so pilot totals are a smoke check, not a model ranking.

Mac review found literal dotted keys incorrectly expanded into nested objects (Azure), missing required properties and schema-reference text emitted as instance data (court), and UUID-pattern failures (court). Unmasked filler controls also failed: invalid array length or a response that was not exactly one requested JSON value. The whole-schema compiler rejected the court's `oneOf` and haptic conditional keywords; no approximations were enabled.

[Verified pilot website](http://127.0.0.1:8771/?v=2#study=20261108T222515Z__schema_stress_pilot) · [pilot attempt-link CSV](../experiments/results/20261108T222515Z__schema_stress_pilot/analysis/attempts.csv).

After local review, full run `20261108T224609Z__schema_stress_full` launched on the same pod with unchanged measurement hashes and a 75-minute conservative runtime estimate. It contains all 48 planned cells. The driver pulls and verifies raw results, independently recomputes scores on the Mac, publishes the website artifacts, and stops the pod. The absolute guard deadline remains `1794191932`; this does not begin a new billed session or extend the original cap.

The per-configuration summary exports valid/planned, valid/generated-final (null if no final instance exists), and schema-support coverage. Its `schema_error_keywords` counts validator diagnostics, so one invalid instance can contribute several entries; these are not case counts. Primary plots retain all planned cases.

## Completed full run — verified on the Mac

Run `20261108T224609Z__schema_stress_full` completed all **48/48** cells. Raw inventory verification and every independent scoring/integrity check passed. Measurement walltime was **32m45s**, excluding wrapper preflight/transfer/analysis. The pod was stopped by the driver at **5:21:21 p.m. Central**, about **1h36m** after billing began, inside the approved five-hour limit. Final guard check confirmed `EXITED`, with launchd still loaded, five-minute polling and last exit code 0. The configured 30-minute stopped-pod retention/automatic deletion policy remains active after verified sync; the original stopped pod was not modified.

[Full website](http://127.0.0.1:8771/?v=2#study=20261108T224609Z__schema_stress_full) · [48 attempt links (CSV)](../experiments/results/20261108T224609Z__schema_stress_full/analysis/attempts.csv) · [figure](../experiments/results/20261108T224609Z__schema_stress_full/analysis/performance.png) · [summary](../experiments/results/20261108T224609Z__schema_stress_full/analysis/summary.json) · [validation](../experiments/results/20261108T224609Z__schema_stress_full/analysis/validation.json).

| First-attempt setting | Valid / planned | Schema or serialization error | Filler-control failure | Unsupported | Incomplete |
|---|---:|---:|---:|---:|---:|
| Organic, no decoder | 5/12 | 7 | 0 | 0 | 0 |
| Organic, strict llguidance | 3/12 | 1* | 0 | 8 | 0 |
| Required-field filler, no decoder | 3/12 | 2 | 6 | 0 | 1 |
| Required-field filler, local llguidance | 11/12 | 0 | 0 | 0 | 1 |

There were **zero escape-value errors**. Valid completed instances reached actual depths **6–9** (root zero), including the canonical template outputs. Three schemas, four models and one attempt per cell remain a small descriptive study; no uncertainty estimate or broad model ranking is justified.

**Important qualification to the decoder row:** its one scored error is Mistral-7B repeating `createOptions`. Our declared parser rejects duplicate keys. A conventional last-key-wins parse of that same response validates against the original schema, independently checked on the Mac. Thus all four compiler-supported organic constrained responses satisfy parsed-instance schema validation under last-key-wins semantics. This is a serialization-policy gap, not evidence that the decoder generated a schema-invalid parsed instance. Eight remaining cases were rejected before generation because strict llguidance 1.9.1 does not support the required `oneOf` or conditional constructs. These support results apply to this backend/version/settings, not constrained decoding in general.

Concrete full-run examples:

- [Qwen3-14B: literal `properties.desired` became a nested `properties` object](http://127.0.0.1:8771/?v=2#study=20261108T224609Z__schema_stress_full&attempt=38aeaa8f5a54340500c65a3c). Missing required dotted keys and disallowed replacement keys.
- [Mistral-7B: missing required fields and `$ref` emitted as instance data](http://127.0.0.1:8771/?v=2#study=20261108T224609Z__schema_stress_full&attempt=07614741ee89e7859e09dd23).
- [Mistral-Small-24B: UUID-pattern failures](http://127.0.0.1:8771/?v=2#study=20261108T224609Z__schema_stress_full&attempt=6be217039f5039fc6ffcb374).
- [Mistral-7B: duplicate key despite whole-schema masking](http://127.0.0.1:8771/?v=2#study=20261108T224609Z__schema_stress_full&attempt=355b8b15cda3ccb068b945c3). See the serialization qualification above.
- [Qwen3-14B: constrained filler exhausts the budget in a string slot](http://127.0.0.1:8771/?v=2#study=20261108T224609Z__schema_stress_full&attempt=ed10114cb4efe43870f92200). At `avgjoerelse.avgjoerelsePrSiktetTiltalt[0].resultat[0].grunnlagstekst`, it repeatedly emits `\u0000` escapes without completing the string: 3,779 tokens in that call, 4,096 final/control tokens in aggregate. Those escape sequences are legal string content; the measured failure is noncompletion, not malformed escaping. No retry or repair was applied.
- [Qwen3-8B: unmasked filler exhausts its aggregate budget](http://127.0.0.1:8771/?v=2#study=20261108T224609Z__schema_stress_full&attempt=dc14ad51fce451b5d9170078). It emits whole objects when asked for individual values, so this is also evidence about the typed-value interface, not an arbitrary-template impossibility result.

The narrow result is that **structure plus local masks completed 11/12 valid instances, with no completed schema-invalid instance**, while prompt-only generation and unmasked typed-value filling remained unreliable here. Remaining observed gaps are backend feature coverage, strict serialization policy, control-interface compliance and completion within a token budget. This study does not establish a failure rate for all JSON schemas or compare every state-of-the-art engine.


## Expanded 24-schema follow-up

The user approved a new diverse 24-schema suite with required depth reported separately. See the [expanded executable spec, full task inventory and verified results](../experiments/specs/20261108__schema_stress_24/README.md): 12 original schemas from each benchmark, 24 valid witnesses, 89 negative examples, 384 full cells, unchanged models/axes/budgets, a new 16-cell pilot and a separate Vista GH200 hardware cohort selected by the user. The original three-schema results above remain frozen and are not silently replaced or pooled. Four-node `gh-dev` task sharding completed both full batches; canonical run `20261109T091632Z__schema_stress_full` passed Mac inventory/scoring checks and website publication on November 9 at 4:28 a.m. Central. All 384 attempts are preserved, with no answer retries or repair. The first batch required an assembly-checker correction; its original raw answers were reused unchanged. [24-schema website](http://127.0.0.1:8771/?v=8#study=20261109T091632Z__schema_stress_full) · [384 attempt links and depth measurements](../experiments/results/20261109T091632Z__schema_stress_full/analysis/attempts.csv). The expanded report separates engine coverage, noncompletion, filler-control failures and constructor limitations from schema errors.
