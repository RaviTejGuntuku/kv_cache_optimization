# Structured-output accuracy and KV compression: follow-up experiment

Status: authorized session provisioned; GPU pilot running. Updated November 2, 2026.

## Questions and scope

1. Can models satisfy schemas, and do failures persist across model families?
2. On BFCL, does requiring structured output reduce task accuracy relative to equivalent relaxed output?
3. Does KV compression cause additional answer or compliance failures, and does schema enforcement change that effect?
4. Does the inference runtime or constraint engine affect the same model's results?

Cross-family failures establish prevalence, not an inherent limitation of neural networks. Parser-aware speculative decoding is a later intervention, not part of this baseline grid.

## Corpus: 400 underlying tasks

| Source | Tasks | Native purpose and selection |
|---|---:|---|
| SchemaBench | 100 | Generate a document satisfying a schema; stratify complexity and constraint types |
| JSONSchemaBench | 100 | Generate documents for real-world schemas; stratify source, complexity, prompt length |
| BFCL | 200 | Correct function selection and arguments; 50 each simple, multiple, parallel, parallel-multiple |

Freeze seed, dataset revisions, IDs, evaluator versions, prompts, and schemas before model evaluation. Check overlap between schema sources; report or remove duplicates before freezing. Do not expand schemas into repetitive fixed-cardinality arrays as in the previous study. Schema validity does not establish reasoning accuracy.

BFCL is function calling, not universally literal JSON text. Our JSON call serialization is a labeled adaptation; preserve its function/argument evaluator. A relaxed-format BFCL control requests identical semantic content, with a frozen extraction procedure and ambiguous extraction reported separately. No relaxed-format control for schema-only generation: removing the schema removes the task.

Inspect natural input/output lengths in the pilot. If insufficient context pressure exists, add a separately frozen BFCL long-context extension; do not invent irrelevant padding or conflate multi-turn with single-turn results. Exact length strata remain pending pilot inspection.

## Model candidates and platforms

| Family | Models | Platform |
|---|---|---|
| Qwen | Qwen3-8B; Qwen3-14B | RunPod |
| Mistral | Mistral-7B-Instruct-v0.3; Mistral-Small-24B-Instruct-2501 | RunPod |
| OpenAI | GPT-5.4 mini; GPT-5.5 | API |
| Anthropic | Claude Haiku 5.5; Claude Sonnet 5.5 | API |

These are candidates, not established capability matches. Verify availability and pin snapshots before execution. Use a separate BFCL calibration sample to characterize baseline capability; do not select models based on observed schema failure rates. Report calibration separately from the frozen evaluation set. Fix reasoning effort where supported; do not claim equal hidden reasoning budgets across providers.

OpenAI/Anthropic: ordinary raw-text API responses, inline schemas, no tools, JSON mode, structured-output enforcement, repair, or quality-based retries. Save exact text, finish reason, model ID, token usage, settings, and latency. Infrastructure retries must be recorded, not confused with semantic retries. No internal KV or attention measurements are available through these APIs.

## Blocks

### A. Rerun 36 interrupted historical conditions

Keep the original task prompts, model revisions, cache policies, and greedy settings. This historical corpus stays separate from the new 400-task corpus. Preserve all original attempts and link retries explicitly.

Pilot three representative interrupted conditions to measure throughput with compact logging. Set and approve longer per-case and session limits from the pilot. No generation-token ceiling; preserve all emitted tokens even when KV entries are removed. Native positional limits remain. EOS is not guaranteed; distinguish time limits, position limits, and crashes from completed-response errors. Record irreversible prefix violations even if an attempt is unfinished. Do not claim all tasks passed merely because all attempts stopped.

### B. FULL-context references and selected API follow-up

Open-model references: Qwen3-8B, Qwen3-14B, Mistral-7B-Instruct-v0.3, and Mistral-Small-24B-Instruct-2501. The full target corpus gives each model 400 schema-requested unenforced tasks, 400 XGrammar schema-enforced tasks, and 200 relaxed BFCL controls at FULL KV. Coverage expands incrementally under the session limit. Mistral-Small-24B-Instruct-2501 is FULL-only; it does not run the eviction sweep. It provides a stronger reference without multiplying its expensive inference across cache budgets.

OpenAI/Anthropic are deferred until smaller open-model results identify a hard subset. Define F as the deduplicated union of original task IDs with a completed, unsuccessful structured attempt under any scheduled setting of Qwen3-8B, Qwen3-14B, or Mistral-7B-Instruct-v0.3. A proven irreversible schema violation in an incomplete prefix also qualifies, but pure timeout/infrastructure failure alone does not. Preserve all selecting model/configuration/error metadata. Tag whether failure occurred at FULL, only under eviction, or both; frozen missing measurements remain unknown, not successes.

For each of the four candidate API models, run F once in raw, schema-requested text mode. Also run the BFCL subset of F once in relaxed mode to assess underlying capability. No provider-enforced output mode. Calls per API model = |F| + |F ∩ BFCL|; four models total = 4 × (|F| + |F ∩ BFCL|), at most 2,400 evaluation calls. Infrastructure retries/calibration are separate. Freeze F before inspecting API outputs and do not adapt it to API performance.

Report API schema/task success conditional on this selected hard subset, not whole-corpus accuracy or an unbiased model ranking. For matched comparisons, rescore every open model on the exact same F and stratify by why the task was selected. API success on an eviction-induced failure does not isolate architecture: APIs retain their own uncontrolled internal context. The API follow-up is a later separately budgeted phase, not an excuse to extend the 10-hour GPU session.

### C. Eviction and enforcement on three smaller open models

Models: Qwen3-8B, Qwen3-14B, Mistral-7B-Instruct-v0.3.

Structured decoding arms: schema requested but unenforced (400); XGrammar schema-derived enforcement (400). Add relaxed BFCL (200) as a semantic control, not a fourth constraint engine. The schema request remains identical in both structured arms. JSON-syntax-only enforcement and KV quantization are omitted from the current scope. Still measure JSON syntax conformance separately from schema conformance. Compare unenforced and XGrammar within each task batch across cache settings; D defines their integration and support checks.

Cache conditions: FULL once (100%), FIFO at 75/50/25%, H2O at 75/50/25%: seven conditions. Ratios refer to measured KV bytes including metadata divided by hypothetical full-precision KV bytes for the same processed-token count. Report achieved ratios throughout generation. Input length remains a task characteristic, not an additional factorial sweep.

FIFO removes oldest entries; H2O retains recent entries and entries with high accumulated attention under a frozen implementation. Freeze reserves, aggregation, prefill treatment, and eviction scheduling. Hold weights, weight precision, positional treatment, prompts, and generation settings fixed. This study tests eviction as one form of compression, not compression families generally.

Counts for the full target corpus: 3 models × 7 cache settings × (400 × 2 structured arms + 200 relaxed controls) = 21,000 responses. Add 1,000 FULL-only 24B responses = 22,000. No separate engine-grid responses are added: D is integrated into C. Counts assume a common runtime baseline; any additional backend-specific controls must be budgeted explicitly. This restores the 22,000-response single-engine scope after removing unavailable DOMINO. The session targets useful completed batches, not a promise to finish this entire grid in ten hours.

### Batch order and anytime coverage

Freeze batches of 40 tasks: 10 SchemaBench, 10 JSONSchemaBench, 20 BFCL (five per category), balanced by complexity and length. For each smaller model, each task has matched unenforced/XGrammar arms with identical input and generation settings apart from masking.

1. Pilot integration, schema coverage, throughput, and interrupt/resume before scaling.
2. First establish FULL comparisons for the first batch across all three smaller models, including relaxed BFCL controls.
3. On that same batch, evaluate FIFO/H2O at 50% and 25% retention, completing both structured arms at each setting.
4. Fill 75% retention and relaxed BFCL eviction controls to complete the batch matrix.
5. Expand to the next frozen batch, preserving cross-model coverage. Group work within loaded models to amortize loading; exact worker placement depends on pilot timings.
6. Run a bounded FULL-only 24B reference sample and a separate bounded historical-rerun queue. These cannot consume the entire smaller-model comparison budget.
7. Reserve the final retry/delivery period as specified below.

A complete 40-task batch costs 3 × 7 × (40 × 2 + 20) = 2,100 smaller-model responses. FULL-only 24B adds 100 responses per batch if scheduled. Prioritize completing matched cells over opening new batches near the deadline. Keep failed/unsupported engine cells visible, and report comparisons on the common supported subset alongside coverage for each arm. The two-arm comparison must be available incrementally, not deferred to the end of the study.

### D. Integrated constraint comparison: unenforced and XGrammar

Use the same tasks in each batch and the cache/model scope of B/C. This is part of the main sweep, not a separate late-stage experiment. Compare:

| Enforcement level | Requested output | Decoder restriction |
|---|---|---|
| `none` | JSON satisfying the task schema | No grammar mask |
| `schema` | Same JSON/schema request | Grammar/constraints derived from the task schema |

For this session, evaluate XGrammar against the unenforced baseline. DOMINO is unavailable: the authors’ eth-sri/domino repository is empty (verified 2026-11-02), and the user explicitly approved omitting it. Do not substitute another engine or count unavailable DOMINO cells as model failures. DOMINO here means the constrained-generation algorithm from “Guiding LLMs The Right Way” (2024), not other similarly named speculative-decoding work.

DOMINO is a subword-aligned constrained-decoding algorithm; XGrammar is a structured-generation library integrated with an inference runtime. llama.cpp is omitted from the current study; it is an inference runtime, not another model. These mechanisms restrict token selection and do not guarantee semantic task correctness.

Match checkpoint, tokenizer, chat template, prompts, generation settings, and comparable unquantized weight precision. Fix hardware for speed comparisons and document conversion/numerical differences. Where feasible integrate constraint implementations into the same backend; otherwise label the comparison runtime-plus-constraint rather than attributing all differences to the grammar algorithm. Freeze grammar normalization, whitespace policy, and schema converters. Check that equivalent constraints are actually enforced, rather than merely accepting the same schema input.

Validate against the original schema. Compare correctness on the intersection of supported schemas, and separately report coverage on all scheduled tasks for every engine. Compilation success alone does not prove full constraint support. Reject silently dropped required constraints from the supported subset. JSON-syntax-only enforcement is not scheduled in this revision.

Engine measurements are included in B/C counts. Share the unenforced baseline only when runtime and all other settings match. If integrations require different backends, add and label matched backend controls before launch rather than silently attributing backend differences to constraints. llama.cpp and KV quantization are deferred outside this study.

## Formal outcome contract (v2)

### Unit and eligibility

One record is one selected attempt for `(task_id, model_snapshot, runtime, output_mode, enforcement_level, constraint_engine, cache_method, cache_configuration, seed, replicate)`. Preserve all attempts separately; select the planned attempt, never the best response. Historical retries are reported separately from the new fixed-budget study. Reused controls reference one measurement and are not independent observations.

Before inference, set `eligible: boolean` and `exclusion_reason: string|null`. A schema-enforced condition is eligible only if the engine supports every required constraint and compilation succeeds. Unsupported conditions are excluded from model outcome denominators, but report `eligible / scheduled` as coverage, with integer counts. Never mark a failed generated response ineligible. Unexpected runtime failures remain eligible attempts.

### Output mode and enforcement are independent

`output_mode: structured | relaxed`. Structured includes SchemaBench, JSONSchemaBench, and BFCL JSON calls, whether enforcement is off or schema-derived. Relaxed is the BFCL prose control only.

`enforcement_level: none | schema`; `constraint_engine: none | domino | xgrammar`. Relaxed output requires enforcement/engine none. Unenforced structured output also has engine none. Record runtime and engine versions separately.

### Three measured outcomes

| Field | Type | Definition |
|---|---|---|
| `json_syntax_ok` | boolean or null | For a completed structured attempt: true iff the entire response parses as exactly one JSON document (JSON whitespace allowed; no prose/fences). Otherwise false. Null for incomplete or relaxed attempts. This is JSON CFG conformance, not general schema conformance. |
| `schema_ok` | boolean or null | For a completed structured attempt: true iff json_syntax_ok is true and the original schema validator accepts the document. Invalid JSON therefore gives false, not null. Null for incomplete or relaxed attempts. Full schema validation is broader than CFG recognition. |
| `bfcl_task_ok` | boolean or null | For completed BFCL attempts in either output mode: true iff a frozen deterministic decoder recovers the predicted calls without content repair and the BFCL evaluator accepts functions and argument values. Incorrect calls, malformed/ambiguous/unrecoverable completed output, or refusals are false. Null for incomplete or non-BFCL tasks. |

For BFCL semantic extraction, ignore only explicitly specified formatting wrappers when unambiguous; never infer missing arguments, fix values, or guess calls. Record decoder version. Thus bfcl_task_ok may be true while json_syntax_ok is false. A schema-valid document can also be semantically wrong.

`success: boolean` is a derived summary, not a fourth measured outcome. It is false unless completion is complete. For schema-only tasks it equals schema_ok; for structured BFCL it equals schema_ok AND bfcl_task_ok; for relaxed BFCL it equals bfcl_task_ok. Equality here means the applicable fields are explicitly true.

Examples for completed attempts:

| Response | json_syntax_ok | schema_ok | bfcl_task_ok |
|---|---|---|---|
| Malformed JSON with no recoverable BFCL call | false | false | false |
| Valid JSON missing a required field (schema-only task) | true | false | null |
| Schema-valid BFCL call with wrong city | true | true | false |
| Correct BFCL call in relaxed prose | null | null | true |

### Completion is status, not a fourth accuracy metric

`completion` is an enum: `complete | time_limit | position_limit | output_limit | user_stop | infrastructure_error`.

Complete means normal model/API termination, not successful JSON closure. A naturally terminated refusal is complete and fails the applicable primary outcomes. Premature EOS on partial JSON is complete with `json_syntax_ok=false` and `schema_ok=false`. A closed JSON prefix followed by a time limit is still incomplete. `output_limit` records unavoidable provider output limits; no intentional generation-token ceiling is added to open-model runs.

### Exact aggregate definitions

Let E be eligible attempted records in a reported cell, C the subset with `completion=complete`, S the structured-mode subset of E, and B the BFCL subset of E.

| Reported quantity | Numerator / denominator | Unit |
|---|---|---|
| Primary: end-to-end success | count(success=true) / count(E) | percent |
| Conditional JSON syntax compliance | count(json_syntax_ok=true) / count(C ∩ S) | percent |
| Conditional schema compliance | count(schema_ok=true) / count(C ∩ S) | percent |
| Conditional BFCL task accuracy | count(bfcl_task_ok=true) / count(C ∩ B) | percent |
| Completion coverage (supporting) | count(C) / count(E) | percent |
| Engine coverage (supporting) | eligible scheduled conditions / all scheduled conditions | percent |

Multiply fractions by 100. Always show numerator and denominator. Zero denominator yields null / “N/A”, never zero. Null values never become successes. Conditional rates must appear with completion coverage; end-to-end success includes operational failures, so it is not pure model accuracy. Pending/not-started conditions are not attempted; show their integer count separately. Report rates by benchmark/model/output mode/enforcement level/constraint engine/cache/runtime, not just a pooled number.

### Diagnostics, not additional primary outcomes

For a completed structured response, `format_error: none | output_contract | json_syntax | schema`, using that precedence. Output-contract errors mean a recoverable JSON document with forbidden surrounding material; malformed JSON is syntax; schema is considered only after successful parsing. Keep all detailed validator errors separately with keyword, paths and source spans. `refusal: boolean` is a diagnostic flag.

For an incomplete prefix, `irreversible_schema_violation: boolean|null`: true only with a recorded proof (for example too many completed top-level array items); null means not established. Do not use false to claim that the unfinished response would pass. This flag does not replace completion status or populate final format/task outcomes.

### Systems measurements (secondary)

`latency_seconds: float>=0`, `output_tokens: integer>=0`, `peak_kv_bytes: integer>=0|null`, `peak_device_memory_bytes: integer>=0|null`. Null means unavailable, never zero. Keep timing boundaries and token accounting explicit; API billed reasoning tokens are separate from visible output tokens.

At token step t, `kv_retained_ratio[t] = actual_KV_bytes[t] / full_precision_KV_bytes_for_same_processed_tokens[t]`, including metadata and residual buffers. Report a time series and its median/range; no ratio when denominator is zero. Memory and throughput comparisons require matched hardware/batching and exclude tracing overhead or report it separately. These measurements support the quality/memory tradeoff; they are not additional correctness categories.

## Analysis and parser/attention diagnostics

Paired FULL-versus-compressed, enforced-versus-unenforced, and structured-versus-relaxed comparisons. Count correct→incorrect and incorrect→correct transitions. Cluster uncertainty by underlying task, account for reused controls, and report per-benchmark results rather than only a pooled rate. Analyze compression × formatting interaction, not only aggregate compression effects.

For a selected open-model diagnostic subset: replay identical prefixes to compare next-token distributions, attention-output vectors, and parser status. Measure removed FULL-attention mass for eviction ; quantization diagnostics are deferred. Compare with free generation outcomes. Attention correlation alone is not causal evidence; later test parser-relevant retention against equal-budget matched control retention. Diagnostic subset size/features are not yet frozen and are outside baseline run counts.

Later parser-aware speculative decoding: compare target-only constrained decoding, ordinary speculation with equivalent constraints, and parser-aware drafting. Measure acceptance length, rejection location, parser cost, latency, memory, and task quality. Exact verification should preserve the selected target decoder behavior; compressed target KV changes the target itself. This intervention is not authorized for execution by this document.

## Incremental execution, interruption, and resume contract

This is a required implementation gate, not a claim that the current runner already provides all guarantees below. Interrupting the study must never require repeating the entire job.

### Durable units and state

- Freeze an experiment manifest and deterministic `condition_id` from task, model snapshot, runtime/engine versions, output/enforcement mode, cache configuration, seed, replicate, and evaluation version. Each execution receives a distinct `attempt_id`; retries link to their parent. Changes to a condition create a new ID, never overwrite measurements.
- Persist each attempt independently. State enum: `pending | running | completed | interrupted | failed`. Scheduling state is separate from semantic success and completion reason. A completed attempt may contain an incorrect answer.
- On attempt finalization, atomically write the raw record and checksum, then append a durable completion event. A partially written file is never treated as committed. Resume verifies checksums and reconciles files/events; it skips every verified finalized condition unless an explicit retry policy schedules another attempt.
- Persist token deltas and progress checkpoints during open-model generation (target interval <=30 seconds), including elapsed time, token index, cache configuration, and collected diagnostics. A crash may lose only the uncommitted suffix; do not discard earlier verified attempts. Stream API output where available, recording incomplete transport streams distinctly.
- A shutdown stops admission of new conditions, flushes available partial output, marks active attempts interrupted with reason `user_stop`, and syncs available artifacts. Forced termination may prevent flushing; reconciliation marks abandoned running attempts interrupted with the last durable checkpoint. Add `user_stop` to the completion-reason enum.

### Resume semantics

The minimum guarantee is study-level resume: completed work is not rerun; only pending work and eligible interrupted attempts are scheduled. Mid-generation continuation is NOT guaranteed by a saved text prefix. Exact continuation requires compatible model, positional, KV-cache, compression-policy, parser and RNG state. Without that full checkpoint, restart only the interrupted condition from its original prompt and keep the original partial attempt. Never replay an evicted prefix into a fresh full cache and call it an equivalent continuation.

### Incremental reporting and task coverage

- Sync raw artifacts to the Mac periodically (target <=60 seconds while connected) and on shutdown. GPU machines collect raw data only. Derive and atomically publish local summaries after each sync; expensive trace visualization must not block outcome statistics.
- Expose a timestamped snapshot at any time, filterable by benchmark, task, model, runtime/engine, enforcement mode, cache policy and retention level. Include integer counts for scheduled, pending, running, completed, interrupted, failed, scorable, and successful attempts/conditions; distinguish attempt counts from unique conditions and reused controls.
- Live primary rates use finalized eligible selected attempts; running records are shown separately and excluded until finalized. Report coverage against all scheduled conditions alongside every rate. Finalized interruptions count as unsuccessful for end-to-end success but remain null for final syntax/schema/BFCL outcomes. Keep original-budget and retry summaries separate.
- Report paired comparisons only on tasks with both relevant measurements finalized, and expose the matched task IDs and count. Label incomplete paired coverage; never fill missing cells with zeros or reuse unrelated results.
- Schedule deterministic task cohorts across benchmarks/length strata and make matched FULL/eviction/mode comparisons available incrementally within each loaded model. Balance this with model-loading cost; do not promise all models are represented at every early checkpoint. Each snapshot states which model/task sets are actually covered.

### Required pilot acceptance checks

1. Finish at least two conditions, interrupt a third, and inspect the partial snapshot without waiting for playback export.
2. Restart: verify the two finalized records/checksums are unchanged and are not generated again; retry or resume only the interrupted condition and pending work.
3. Confirm summary counts, original-versus-retry provenance, paired coverage, and UI filters agree with raw records.
4. Confirm an unfinished temporary record cannot appear as a completed measurement. Do not scale up until these checks pass.

## Time-budget and retry policy

- Target 8 hours; hard stop at 10 hours including final local delivery. API follow-up has a separate budget to be agreed before API execution.
- Pilot short/medium/long tasks for each model, including previously problematic tasks. Measure normal completion times with compact tracing and relevant decoder configurations. Exact per-case seconds are frozen after the pilot, not invented in advance.
- Set time budgets by model and task-length stratum, with headroom beyond observed normal completion times. Use the same budget across eviction configurations and output modes within each stratum. If many pilot cases time out, adjust the proposed scope or hardware before launching; do not simply impose aggressive cutoffs.
- Exceeding a case budget stops that attempt, saves its full emitted prefix, and marks it incomplete. Never delete its task from the denominator. No intentional generation-token cap; native position/provider limits remain distinct.
- Reserve the last 1–2 hours of the session for one longer retry of interrupted attempts and final delivery. Reserve the final 30 minutes for sync/verification/export; admit retries only if they fit before that boundary. Stop earlier if the pilot shows delivery needs more time.
- Prioritize retries round-robin across model/stratum/configuration groups using a frozen ordering. Preserve original and retry records and report fixed-budget outcomes separately from latest-attempt outcomes. No best-of-two selection. Greedy restarts usually reproduce their prefix; a retry needs more time or faster equivalent execution, not just another identical cutoff.
- Runs still unfinished remain incomplete. Tasks not started by the global deadline are pending/not-run and are reported separately. The session limit is a resource guarantee, not a guarantee of EOS or complete grid coverage. Guard remains enabled; do not silently extend the session.

## Execution gates and artifacts

1. Freeze corpus/evaluators and validate schema support; save a manifest.
2. Pilot GPU and API paths, compact logging, measured memory ratios, and termination behavior.
3. Report projected costs/runtime and exact selected GPU count/type/hourly rate; Use the user’s explicit authorization for this session (2026-11-02); no repeat approval is required. Report the selected hardware and hourly price before provisioning. Target eight hours with a hard maximum of ten hours for the GPU execution session, including pilots, model loading, synchronization, and final local delivery. The grid requires pilot-based feasibility validation. Before launch, use a throughput pilot and explicit selected scope/hardware to demonstrate feasibility; never silently reduce the grid or extend the deadline. Stop GPU generation early enough to deliver locally within the limit. API cost is not an outcome or recorded study metric.
4. Run approved scope with guard enabled. Sync raw GPU artifacts to Mac before analysis/graphs.
5. Export results, per-condition provenance, raw output, error locations, and trace links. Preserve original measurements; show planned runs separately from measured data.

Use greedy open-model decoding. For APIs, record supported sampling/reasoning controls and repeat a diagnostic subset if needed; do not promise bitwise reproducibility. Store token deltas/checkpoints rather than repeated full-prefix traces. No billed sessions or API experiments were launched by writing this spec.

## Sources

- SchemaBench: https://github.com/thunlp/SchemaReinforcementLearning
- JSONSchemaBench: https://github.com/guidance-ai/jsonschemabench
- BFCL: https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- llama.cpp grammars: https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md
- llama.cpp server: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

- DOMINO constrained generation: https://arxiv.org/abs/2403.06988
- XGrammar: https://xgrammar.mlc.ai/docs/latest/start/quick_start.html

## Session readiness (2026-11-02)

The current session is authorized, with a ten-hour wall-clock hard stop beginning at pod creation. No billing has begun during local preparation. DOMINO is omitted by explicit user choice. The gated Meta checkpoints were replaced by ungated Mistral checkpoints with user approval. No substitution of model checkpoints is permitted silently. Pilot acceptance remains mandatory before the main sweep.

## Implementation freeze notes (2026-11-02)

- Source manifest: `experiments/data/schema-json-followup/tasks.json`, frozen before model evaluation. SchemaBench uses 40 Complex schemas from the explicitly saved Drive listing and 60 Escape Translation tasks; this is a bounded-source sample, not the entire benchmark distribution. JSONSchemaBench uses 20 each from Github_easy, Github_medium, Github_hard, Glaiveai2K and JsonSchemaStore test subsets. BFCL uses the four agreed categories, 50 each. Source hashes/revisions are stored. External schema references and schemas exceeding 24,000 characters are excluded before selection; exclusions are recorded.
- BFCL JSON serialization is an array of `{name, arguments}` objects. Python parameter type names are mapped to equivalent JSON types, preserving constraints. The pinned official AST checker scores function/argument semantics. Its provider registry is replaced only with a fixed `underscore_to_dot=False` adapter because original function names are preserved; scoring logic is unchanged.
- The relaxed BFCL control uses unmasked Python-style keyword calls, one per line, with literal argument values and deterministic AST extraction. It is a non-JSON format control, **not unrestricted prose reasoning**; that limitation must accompany conclusions. No LLM judge, repair, or value guessing is used.
- SchemaBench Escape scoring uses the original verification schema; masking uses the supplied model schema. Consequently, token-reproduction requirements communicated in the prompt can still fail under grammar enforcement.
- The initial conservative XGrammar support whitelist covers types, properties, required fields, additionalProperties, items, array cardinality, enum/const, anyOf and local references. Compilation and adversarial acceptance checks must also pass. Other constraints remain explicitly unverified/unsupported; do not claim complete JSON Schema support or score exclusions as model errors. The preliminary static split is 242 candidates / 158 unverified out of 400; final eligibility follows compilation checks.
- Prefill processes the complete prompt before pruning. Retention fractions apply after prefill and each subsequent forward. Original RoPE positions remain unchanged. FIFO keeps newest entries. H2O retains half its available entries by recency and half by cumulative attention score per KV head, summing its associated query heads; stable ties prefer newer positions. Capacity accounts for int64 position metadata and float32 H2O scores in addition to BF16 KV. This is a dynamic retained-byte intervention; first-token logits are computed before prefill pruning.

## Active session

Run `20261102T172210Z__schema_json_followup`, pod `elhm1tytfvv8x8`: one H100 SXM 80GB at $3.99/hour. The requested two-A100 instance was unavailable and no pod was created by that failed request. Models run serially in balanced blocks on this H100. Creation: November 2, 2026 17:22:17 UTC (11:22 AM Central). Absolute hard cutoff: November 3 03:22:17 UTC (November 2 9:22 PM Central). The lifecycle guard stops earlier at 02:52:17 UTC; generation is planned to stop by 01:52:17 UTC and Mac delivery/stop by 02:22:17 UTC. None of these deadlines may be extended. Pilot success remains a gate for main measurements.

## Authorized full-corpus API extension — November 2, 2026

This extension supersedes the failure-subset-only API plan for the two models below. The larger GPT/Claude candidate arms remain deferred. Run on the Mac concurrently with RunPod; it does not extend any GPU deadline.

- Models: `gpt-5.4-mini-2026-03-17` and `claude-haiku-5-5`, subject to live account access. These are smaller-tier cross-provider references, not empirically matched capabilities. Preserve returned model IDs; Claude alias stability is not guaranteed.
- Corpus: exact frozen400 underlying tasks (100 JSONSchemaBench,100 SchemaBench,200 BFCL). One schema-requested raw response per task/model:800 nominal calls. No extra relaxed BFCL arm in this extension. Reuse exact inline-schema prompts and existing validators.
- No provider-enforced schemas, JSON mode, tools, output repair, or quality-based retries. Provider context/cache internals are unobserved; label retention `provider_managed`, not experimentally controlled FULL KV.
- OpenAI: reasoning effort none, temperature0. Claude: adaptive thinking, low effort, omit unsupported temperature/top-p/top-k. These settings do not establish equal reasoning budgets or exact reproducibility.
- Stream responses to local per-attempt event files; seal final outputs with checksums. Record request payloads excluding credentials, returned model, finish reason, usage, request ID, latency and transport status. Score only visible text, without stripping Markdown or repairing JSON.
- Six-call pilot: shortest frozen prompt in each benchmark on each model. Pilot cases count toward800. Expand only after all six terminate normally and transport/scoring work; schema/task failures do not fail the infrastructure gate. Account failures block expansion.
- Initial concurrency2 per provider, per-case wall budget600 seconds, provider output maximum128000 tokens. Output-limit/transport/deadline outcomes are incomplete, with syntax/schema/BFCL outcomes null; normal termination is scored even if malformed. API limits are not grammar failures. No automatic quality retries.
- Local API process has an explicit deadline no later than the existing session hard stop. Progress survives interruption through sealed records; partial streams are preserved. Actual completion time depends on account rate limits and pilot latency.
- Credentials: environment variables or private `~/.config/kv-cache-research/api.env`, permissions600; never commit or copy to RunPod. Credentials were configured locally November2.

Official configuration references: [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini), [Claude Haiku5.5](https://platform.claude.com/docs/en/models/haiku-5-5/overview).

API launch update (November2): local run `20261102T205832Z__schema_json_api`, viewer `http://127.0.0.1:8770/`. Provider gates are independent: all three pilot calls for a provider must terminate normally before expanding that provider. Claude passed and expanded; OpenAI returned `credit_balance_exhausted`, so its expansion is paused pending user funding. Preserve those infrastructure attempts, and retry them explicitly after funding with `retry_of`; never rerun completed pilot responses. Returned schema/task errors do not block an otherwise functional provider.

## Proposed Vista portability pilot — November 3, 2026

Status: runtime diagnostics passed; this real-model pilot awaits explicit approval
to implement and execute. It does not replace or resume a RunPod session or
authorize the full 400-task matrix.

### Question and initial scope

Can the unchanged direct Transformers worker execute frozen JSON follow-up
conditions on Vista GH200 while preserving native/custom greedy equivalence,
the constraint engine, actual KV eviction, original positions, and raw attempt
records? This is a portability gate, not a cross-GPU throughput or quality claim.

Start with Qwen3-8B at the original revision
`b968826d9c46dd6066d109eabc6255188de91218`. Reuse the ten frozen conditions in
`experiments/results/20261102T172210Z__schema_json_followup/pilot_qwen8/manifest.json`:
three tasks at FULL in both none/XGrammar arms, plus the existing FIFO/H2O 50%
retention conditions in both arms. Preserve task IDs, full prompts, token IDs,
schemas, seeds, and the existing 120-second per-case boundary. Hash the source
manifest before deriving a Vista run identity. No new task or schema selection.

The three existing tasks provide representative pilot input lengths. They do
not validate the longest context in the full 400-task corpus; that boundary and
larger model memory checks remain separate gates before any full study.
After this first slice is locally verified, propose Qwen3-14B and Mistral pilots
incrementally. The 24B Mistral arm remains FULL-only. Do not launch them
automatically under this initial pilot approval.

### Proposed runtime and data flow

- Reuse `/scratch/11504/ravitejg/containers/kv-cache-research_vista-cu128.sif`
  and verify its recorded SIF SHA-256 before execution. The scientific worker
  uses Transformers directly; it does not start a vLLM server.
- Reuse the two verified scratch wheels from diagnostic job 1119340 to supply
  XGrammar 0.2.8 and jsonschema 4.25.1 in a separate, hash-verified package
  directory. Retain Transformers 4.57.1 and huggingface-hub 0.36.2. Do not
  modify the SIF or rebuild an image for this pilot.
- Record Torch 2.9.0+cu128 and Python 3.12 as the Vista runtime. RunPod used a
  different Torch build and Python version, so do not merge platforms or require
  cross-platform generated tokens to be identical.
- Stage the exact model/tokenizer revision to scratch in a separate one-node
  `gg` preparation job, maximum 60 minutes, with download progress. Model
  loading/download failures stop before requesting a GPU. No credentials are
  copied from RunPod or committed. Record file inventory and revision.
- Once staging succeeds, request one `gh-dev` node for at most 30 minutes.
  Run the same package/engine diagnostic gate before the real model pilot.
  Record node, driver, GPU, package versions, source hashes, model revision,
  deadline, and Slurm job ID. Preserve useful per-case stdout progress.
- Reuse `benchmarking.grammar_headroom.stream_run` and its journal unchanged.
  Add only the necessary Vista launch/finalization adapter; the RunPod-specific
  coordinator/lifecycle guard is not used on Vista.
- Give the pilot a fresh run ID under scratch. Never resume into the historical
  RunPod result directory. Finalize a raw artifact inventory and checksums,
  then copy the complete run directly to `experiments/results/` on the Mac.
  Verify every inventoried artifact before invoking existing local validators
  or any analysis. Keep the remote copy.

### Invariants and acceptance criteria

- No CPU/disk weight offload, quantization, changes to BF16, altered prompts,
  output repair, generation-token ceiling, or changed eviction policy.
- The native full-KV greedy decode and custom full-KV worker must agree within
  this Vista runtime before measurements; frozen input tokenization must match.
- XGrammar compilation/masking must use 0.2.8 and retain the frozen support gate.
- FIFO/H2O conditions must actually prune KV and preserve absolute positions;
  achieved retained bytes including metadata must respect the frozen budget.
- Attempt identities, progress, finish reason, token sequence, evictions and
  checksums must survive finalization and local retrieval. Timeouts and position
  limits remain incomplete; EOS or schema validity alone does not prove task
  accuracy. Preserve failed attempts; no quality-based retry.
- All scheduled pilot attempts must have an honest terminal record or an
  explicit infrastructure failure. Local checksum verification and existing
  pilot validators must pass before calling this slice ready for expansion.

### Remaining decisions and risks

Approval is requested for this bounded one-model pilot and the minimal Vista
adapter only. Existing diagnostic authorization covered tiny-model checks, not
this real-model experiment implementation. Cold model download time, scratch
quota/availability, and full-model kernel behavior are unresolved. A scratch
package directory is a reproducible pilot mechanism, not a permanently published
runtime; later packaging can be decided from pilot evidence. No full-run runtime
estimate or allocation recommendation follows from the 43-second tiny-model test.
