> SUPERSEDED on 2026-11-09. Historical automatic-translation design only; not authorization to execute. See EXPERIMENT.md.

# Reasoning-on structured generation: accuracy, schema coverage, and performance

Date: 2026-11-09. Status: experiment specification; runner implementation and pilot verification are required before execution. This document defines a new cohort and does not modify or pool the previous runs.

## 1. Question and fixed scope

With reasoning enabled, how much does each existing structured-generation system improve the probability of returning a valid final JSON document, which schemas remain unsupported or incorrectly enforced, and what latency does that improvement cost?

Compare four systems: unconstrained decoding, XGrammar, llguidance, and upstream LMQL. The user requested WGrammar as a fifth system, then authorized excluding it if no runnable public implementation could be found; it is excluded after the availability audit below. Jsonformer is excluded from the primary comparison; SGLang jump-forward is a secondary execution optimization rather than an independent correctness system. Constraints and filling apply **only to final-output production**. Use the same 24 frozen schemas. The user reduced the active scope to **one open model** to shorten execution; use **Qwen3-8B** with native thinking. Keep all four systems and run each schema/system combination once, with no repeated seed trials. The other three model pins below are retained as deferred provenance, not active planned cells.

Here, **accuracy means independent JSON Schema conformance**, not correctness on a downstream semantic task. The task is to generate any valid instance. A successful compiler invocation, valid JSON syntax, and a schema-valid document are three different outcomes.

Primary deliverables are the all-suite validity/latency comparison, a schema-by-system coverage matrix, a failure breakdown, and the observed remaining accuracy headroom. This is a selected stress suite, not a general benchmark ranking.

## 2. Frozen inputs and models

Use [the 24-schema manifest](../20261108__schema_stress_24/tasks.json), its `schemas/` directory, and its evaluator-only `examples/` directory. Manifest SHA-256: `08dbcbd779397afd179ef4e4d43484c9b9773c080b35e3d305cab62388262f24`.

The task IDs are 10, 12, 20, and 25–45, each prefixed `benchmark-stress-`. Preserve source provenance, schema bytes, dialects, and hashes. Valid witnesses and negative mutations are evaluator/preflight inputs; never provide them to a model or filler.

| Model | Revision | Reasoning mode |
|---|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | Native thinking |
| Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` | Native thinking |
| mistralai/Mistral-7B-Instruct-v0.3 | `c170c708c41dac9275d15a8fff4eca08d52bab71` | Prompted reasoning turn |
| mistralai/Mistral-Small-24B-Instruct-2501 | `9527884be6e5616bdd54de542f9ae13384489724` | Prompted reasoning turn |

Only Qwen3-8B is active. Qwen3-14B and both Mistral models are deferred. Their interface descriptions remain documented for a possible later extension; no cross-model conclusions can be drawn from the active one-model experiment. The Mistral setup is an operational reasoning condition, not a claim that these models have Qwen's native thinking switch.

## 3. Reasoning versus final output: the exact boundary

There is no universal `<final>` token. The boundary depends on the model/template.

For both pinned Qwen3 tokenizers, `</think>` is special token **151668**; the chat-response end token is **151645**, and the pinned publisher generation config declares EOS IDs **[151645, 151643]**. Preserve that configured stop set. Render the official chat template with `enable_thinking=True`, generate reasoning without any constraint processor, and stop the reasoning phase immediately after the generated closing-thinking token. Attach the final decoder before computing/selecting the next token. Preserve the prefix and its KV state for ordinary final continuation. See the [official Qwen model card](https://huggingface.co/Qwen/Qwen3-8B).

For each Mistral model, request one unconstrained reasoning-only assistant turn. Its EOS, token **2**, ends planning. Then issue a final-answer turn that retains the schema and the generated reasoning. Only that second turn receives constraints or filling. A textual `</think>` occurring in Mistral output is not a native phase boundary.

The adapter must implement this state transition:

```text
prompt/prefill -> unconstrained reasoning -> verified boundary
              -> final decoder or LMQL program -> returned document
```

Verify boundaries by token IDs and the rendered template, not a substring search over arbitrarily decoded output. Persist raw IDs and the boundary offset. Missing boundary, EOS before the required Qwen boundary, or reasoning-budget exhaustion produces `reasoning_incomplete`; never force-close reasoning or start filling anyway. Repeated reasoning markers in final output are measured output/interface failures, not permission to restart planning.

Run reasoning independently for every request with the same initial prompt and seed across systems. Do not reuse a previously measured reasoning duration or precomputed reasoning artifact as if it were live generation. Record reasoning hashes to diagnose unexpected divergence before final decoding.

## 4. Four primary systems

| System | Final-output mechanism | Frozen configuration |
|---|---|---|
| Unconstrained | Model generates the complete JSON text | No schema masks, filler, repair, or validator feedback |
| XGrammar | Full-schema token masks | Version 0.2.8; `strict_mode=False`, `any_order=False`; record conversion warnings |
| llguidance | Full-schema token masks | Version 1.9.1; primary `lenient=True`, `coerce_one_of=True`; record relaxations |
| LMQL | Execute an upstream LMQL generation query/program representing the schema | Pin upstream commit `fc8edd4457dc5a5e4e595302166bec797582bf53`; no replacement filler or mask engine. Its query representation/translation must pass the compatibility and equivalence gate below. |

Use llguidance's relaxed configuration in the primary four-system comparison because XGrammar also approximates some constraints. This compares the returned documents from their declared best-effort behavior. Independently score every output against the original schema. A relaxation is neither full support nor an automatic failure if the returned document actually validates.

Also run **strict llguidance compilation and CPU mask probes** with `lenient=False`, `coerce_one_of=False`. Report these as coverage diagnostics, not a fifth GPU generation arm. Never mix the previous strict-llguidance generation results into this new primary cohort.

Freeze a shared, audited compiler-input normalization: remove nonasserting `format` annotations at schema positions and expand the TwinCAT schema's three finite literal backreferences into equivalent regex alternatives. Apply it identically wherever relevant; preserve original schemas for prompting and scoring. Save every normalized representation and an edit ledger. Grammar symbol alpha-renaming is allowed if references are updated consistently; JSON property names and values must retain their original meaning. Further rewrites require equivalence checks and a new frozen normalization version. Never delete assertions merely to get compilation to succeed.

### Existing implementation and availability gates

Use upstream LMQL itself, not another custom filler, and retain its generation/constraint runtime. The upstream `lmql.lib.types` interface supports dataclasses, integer/string fields and lists; it is not a complete JSON Schema frontend. The adapter may automatically emit equivalent LMQL programs or regex constraints, but must preserve field names, allowed data values, optionality, branch exclusion, references, and value constraints. Unsupported translations remain explicit schema noncoverage; a toolchain/import failure is an integration blocker. No output repair or post-hoc type coercion is allowed. All upstream model calls, internal speculation, repeated prefills and inserted content must be counted. Before freezing the full run, record the exact query representation, translator dependencies, any compatibility-only patch and source hashes. Never label a custom decoder implementation as LMQL.

The frozen LMQL frontend uses **outlines-core 0.2.14 only for static JSON-Schema-to-regex conversion**; all follow sets, constraints and query execution remain upstream LMQL. Freeze compact JSON whitespace and schema property order as serialization choices. Accept only the advertised finite, closed-object/homogeneous-array/local-acyclic-reference subset and reject unsupported assertions rather than remove them. The current conservative translation accepts task 35 and rejects the other 23 tasks. Those rejections measure **this translation bridge's coverage**, not the expressive limits of LMQL programs. Save each emitted regex/query and rejection diagnostic.

The resident LMTP adapter preserves native HF model generation, uses the pinned tokenizer, mirrors canonical EOS permission to equivalent publisher EOS IDs, excludes padded vocabulary IDs without meanings, and uses upstream 16-token generation chunks and streams every token exactly once. This last compatibility fix avoids duplicate last-token messages with modern Transformers, including early EOS. It does not change LMQL's regex or constraint algorithms. A tiny random-weight CPU model verifies the native model/constraint path and forward/token counters; it is not a study result. Record the adapter source hashes in each manifest.

A native LMQL regex regression is known at the pinned commit: taking the derivative of `\{"color":("red"|"blue")\}` by the empty prefix admits `{"color":blue"}` and rejects the valid `{"color":"blue"}`. Keep this as a CPU diagnostic; do not repair the upstream regex engine or silently replace it. Independent scoring remains authoritative for generated outputs.

WGrammar availability audit, November 9: the paper links to `https://github.com/wrran/wgrammar`; both web access and `git ls-remote` report unavailable/not found. GitHub repository search for `wgrammar` returned zero repositories; the author's public repository list had no matching implementation, and PyPI `wgrammar` returned 404. Broader searches returned the paper and unrelated products, not executable research code. The user explicitly authorized excluding the paper under these circumstances. No WGrammar substitute will be implemented or scored. Keep this exclusion distinct from unsupported schemas. LMQL source was retrieved successfully at the pinned commit above. Vista authentication was renewed by the user.

SGLang jump-forward is excluded as a primary arm because it can accelerate another constrained decoder's execution without defining a separate schema-support policy. Jsonformer is excluded because its small builtin subset adds little coverage for these stress schemas; it is not silently replaced by LMQL in archived cohorts.

### Rewrites are explicit inputs, not relaxed or repaired outputs

The user authorizes semantics-preserving schema re-expression, with automated rewrite rules and an edit ledger. Implement shared, schema-position-aware normalization and preserve every original schema byte. In addition to removing nonasserting format annotations and finite backreference expansion, allow proven local-reference inlining and closed-object presence-exclusive oneOf expansion. For a two-key presence XOR, split into two closed-object alternatives; each must require its selected key and forbid the opposite key while preserving all other constraints. Apply an identical frozen normalized representation to each backend where relevant; provide original schemas for prompting/scoring. Record per-rule preconditions and probe equivalence against valid witnesses, saved negative cases and targeted corner cases. Do not mistake finite probes for a proof, nor treat choosing one valid witness as a semantics-preserving translation. Additional backend-specific representations must record their provenance and exact supported subset.

## 5. Prompts, sampling, and budgets

Use this common task instruction with the complete original schema:

> Produce one JSON instance that validates against the following schema. Any valid instance is acceptable. Reason about its requirements before answering. Return only the JSON instance as your final answer.

Use model-appropriate planning/final-turn instructions as defined above. Keep these identical across the three whole-document systems. LMQL's program/template interface is a declared difference and must retain the original schema and completed reasoning. All systems receive the same original schema and their own generated reasoning, without gold examples.

Use **one attempt per schema/system combination**, batch size one, and one active measured request per GPU. Retain a fixed RNG seed of 0 internally for reproducibility; seed is no longer an experimental axis. Preserve publisher settings per model instead of applying Qwen's sampler to all models. Explicitly freeze the effective `GenerationConfig`, including library defaults for omitted fields:

| Model | Sampling | Temperature | Top-p | Top-k | Basis |
|---|---|---|---|---|---|
| Qwen3-8B and Qwen3-14B | On | 0.6 | 0.95 | 20 | Pinned publisher configs and Qwen thinking guidance; min-p disabled |
| Mistral-Small-24B | On | 0.15 | 1.0 | 50 | Pinned publisher config specifies sampling and temperature; top-p/top-k are Transformers 4.57.1 defaults |
| Mistral-7B-v0.3 | Off: greedy | Inactive | Inactive | Inactive | Pinned config has no sampling overrides; official instruction-following example uses temperature zero |

Qwen config sources: [8B](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/generation_config.json), [14B](https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/generation_config.json). Mistral sources: [Small config](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/9527884be6e5616bdd54de542f9ae13384489724/generation_config.json), [7B config](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/blob/c170c708c41dac9275d15a8fff4eca08d52bab71/generation_config.json), [7B official example](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3). Greedy decoding is an explicit baseline choice for 7B, not a claim that it is universally optimal. Do not add repetition/presence penalties or change model-specific EOS behavior for reproducibility.

Use the same per-model settings in reasoning and final production wherever the interface permits. LMQL's execution/decoding behavior must remain upstream behavior; record interface-specific exceptions and all work. There are no repeated seed rows. Do not interpret a single attempt as an estimate of run-to-run reliability.

Derive separate reasoning/final RNG streams from the seed, model, task, and phase, without a system identifier. Reset the reasoning stream immediately before planning and the final stream immediately before final production; do not reset it per filler value or retry. Freeze template-supplied dates and retain exact prompt IDs.

Allow **4,096 reasoning tokens** and **4,096 aggregate final model-generated tokens** per request. The final budget covers every final subcall and internal retry, not 4,096 per slot. Count upstream direct-logit decisions separately and impose a 512-decision safety limit and a 10-minute request deadline. Budget/deadline exhaustion is `incomplete`, not success or schema rejection. Freeze limits before the full run and record the precise stop reason.

These phase limits are study budgets, not publisher-recommended capability limits. Qwen recommends allowing 32,768 output tokens for most queries. A 4,096-token reasoning cap can suppress reasoning performance, so report truncation and the matched larger-budget diagnostics explicitly; do not describe the capped cohort as the model's unconstrained capability ceiling.

Check each model's actual context limit before every subcall. Never truncate the schema, reasoning, or partial JSON silently. If the interface exceeds context capacity, record `context_limit` and its token accounting.

Pin the GPU runtime to PyTorch **2.9.0+cu128** and Transformers **4.57.1**, subject to the recorded LMQL compatibility gate. Use the same full-precision regime as the previous study: BF16 weights, SDPA, no quantization, no KV eviction/compaction, no attention recording. Retain each system's supported KV behavior; repeated prefills are part of its measured cost.

### Reproducibility policy

Keep the normal performant kernel path. Do not force deterministic algorithms, replace attention kernels, or change sampling temperatures merely to obtain bitwise-identical output. Seed all relevant RNGs, disable training-mode behavior, pin software/hardware, and save effective kernel/backend settings. This controls avoidable differences without treating uncontrolled numerical noise as useful sampling.

The user removed repeated seed trials; do not automatically replay pilot cells. Record worker/GPU identity, software versions, exact token IDs and document hashes. A fixed RNG seed does not establish exact reproducibility; do not claim it from this single-attempt study. Additional execution is limited to required integration debugging, the separately reported warm timing pass, and the specified budget diagnostics. See [PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/2.9/notes/randomness.html).

## 6. Planned cells and execution order

Primary accuracy/cold-request grid: **24 schemas × 1 model × 4 systems × 1 attempt = 96 planned cells**. Unsupported cells remain planned coverage outcomes and need no GPU inference. No additional seed attempts or success-selected retries are planned.

Secondary warm-schema timing grid: seed 0 for all 96 model/schema/system tuples, using a precompiled schema where supported. Keep these results separate from primary accuracy and cold latency; do not use another returned document to improve a primary cell's score. Preserve unsupported tuples as rows here too.

Thus the fixed plan has **192 rows before any budget diagnostics** (96 main attempts plus 96 separate warm timing rows), with fewer actual generations when a system cannot execute a schema. Counterbalance system order within each model/schema/seed block using a frozen schedule. Preload weights before timing; keep hardware, software, precision, and GPU concurrency constant. Warm the model kernels on an unrelated task before measurements.

Parallelism means assigning independent schema blocks to different GPUs/nodes, each with its own Qwen3-8B replica. Using one model does not limit execution to one GPU. Use no tensor/pipeline parallelism, distributed collectives, or cross-GPU communication. Workers write independent artifacts and sync results to the user's Mac. Keep each timed block on its assigned worker and include worker identity when analyzing performance. No automatic pilot replays are planned. Integration smoke/pilot rows and budget diagnostics remain separate from the 192-row main-plus-warm plan.

Vista is the default GPU platform, using a GH200 120GB and the user-maintained image. Pilot/full node counts and walltime are determined after local preflight and pilot timing. This document does not submit or authorize a particular allocation. Before any authorized submission, announce nodes, partition, runtime, and then record the job ID. Build/publish images only through the user. RunPod requires separate permission for the specific billed session.

The user selected a conditional RunPod fallback if the initial Vista job had not started by 4:35 p.m. Central. Job 1132755 actually ran from 4:18 p.m. and completed in 8 minutes 35 seconds; it contained only the declared three-arm smoke. Its artifacts were pulled, hash-verified, rescored and published on the Mac. A subsequent all-four-model/all-four-system pilot, job 1132858, requests four `gh-dev` nodes for 90 minutes and has 96 planned rows (80 cold plus 16 warm). Its long queue estimate is a separate reason to consider RunPod; no billed RunPod session may start without the pending specific-session approval. Keep the queued Vista reservation until a substitute session is actually available, then cancel the duplicate before measurement.

The prepared RunPod entrypoint is `scripts/execute_structured_generation_runpod.sh`, for an already approved pod only. It requires pod identity, an approved absolute session deadline and a fixed GPU worker count; it does not provision a pod. Use the maintained Mac lifecycle guard for creation/start/stop and retain inactivity protection. A new published RunPod PyTorch 2.8 image must report `2.8.0+cu128`; the existing published session image may report `2.8.0.dev20250319+cu128`. Both require CUDA 12.8, BF16, SDPA and the same pinned decoder/validator packages. Record the actual version and hardware in every manifest; keep Vista and RunPod cohorts separate. One worker per GPU may process disjoint schema blocks. Run pilot, pull and verify on the Mac, then run the full study only if projected completion fits the approved session. Stop billing at completion or the approved deadline; preserve unsynced disk data.

## 7. Independent final-output scoring and coverage

Use jsonschema **4.25.1**, selecting the original schema's declared dialect; freeze and record the effective dialect when absent. `format` remains nonasserting, matching the preceding study. Validate every completed document against the original schema, never only a compiled projection or a filler template.

Require exactly one complete JSON value. Reject duplicate keys and non-JSON constants. Ignore leading/trailing whitespace, but do not extract JSON from explanatory text, strip Markdown fences, repair escapes, or coerce types. Serialize a LMQL-returned object once with a deterministic standard serializer; this is the library's delivered interface, and its cost belongs to generation time. Store raw text/objects as well as serialized output.

Each primary cell gets one terminal status:

- `valid`: complete final document, independent validator passes.
- `json_error`: returned text fails the serialization policy.
- `schema_error`: complete parseable output violates the original schema.
- `unsupported_schema`: library cannot execute this schema, with an exact diagnostic.
- `reasoning_incomplete`: no valid transition to final production.
- `incomplete`: final-work, direct-decision, or walltime budget exhausted.
- `context_limit`: required inputs exceed the model context.
- `runtime_failure`: software/hardware/integration error, distinct from library schema support.

Report all-suite validity as `valid / planned`, validity among completed documents, completion rate, and unsupported fraction. Keep runtime failures visible but resolve infrastructure defects before accepting a full cohort. Report both schema-level support counts and model/seed-level outcomes; do not multiply one compiler rejection into several independent schema observations.

For every engine/model-tokenizer pair, perform CPU runtime-mask probes through EOS on evaluator-only valid witnesses, invalid mutations, the six trivial values, and targeted interaction regressions. Include overlapping `oneOf`, conditional required fields, uniqueness, pattern plus length, `propertyNames`, and sibling assertions next to `anyOf`. LMQL gets equivalent offline capability checks and GPU output validation, not a fabricated token-mask interface.

Report separate coverage columns: **can execute**, **permits a valid witness**, **blocks tested invalid outputs**, and **observed generated validity**. Successful compilation is only the first column. A finite successful probe set is not proof of full schema equivalence. Keep warnings and ignored/approximated assertions alongside these columns; do not filter them out of primary generation merely because soundness probes fail.

## 8. Performance measurements, including parser/compiler work

Use a monotonic wall clock and GPU synchronization at measured phase boundaries. Avoid per-token synchronization added only for instrumentation. Use identical instrumentation across systems and record CPU hardware/thread settings: compiler and parser work can dominate even when the model runs on a GPU.

For the **primary cold request**, weights and the ordinary tokenizer object are already loaded, but backend/tokenizer metadata and compiled-schema caches are empty. Start the request timer **before schema parsing, normalization, backend setup, and compilation**. Finish after final construction/serialization completes and GPU work is synchronized. Include prompt tokenization, all prefills, reasoning, mask computation, library callbacks, internal retries, and serialization. Perform setup sequentially rather than hiding compilation behind reasoning in the headline experiment.

Measure and store:

| Quantity | Definition |
|---|---|
| `T_setup` | Schema parse/normalization, backend metadata, parser/compiler/filler initialization |
| `T_reason` | Reasoning prompt preparation, prefill, unconstrained generation through the verified boundary |
| `T_final` | Final input preparation, all final prefills/model work, masks/control decisions, filling, and serialization |
| `T_request` | Direct cold wall-clock measurement of `T_setup + T_reason + T_final`, plus any unassigned request overhead |
| `T_validate` | Independent evaluation after return; excluded from generation time and reported separately |
| `T_verified` | `T_request + T_validate`, the time to obtain and check the delivered document |

Record model-loading/process-startup and artifact-writing time separately. Neither belongs to the resident-model request comparison. Unsupported compile failures have their own time-to-rejection distribution; do not let fast rejection make a system's generation latency appear better.

Within `T_setup`, retain separate schema-normalization, backend-tokenizer initialization, and parser/compiler durations. Save the direct `T_request` measurement even if component sums differ slightly because of measurement overhead.

Report **all** of the following rather than one ambiguous tok/s number:

1. Reasoning throughput: `N_reason_generated / T_reason`.
2. Final-stage model throughput: `N_final_generated / T_final`, including repeated final prefills and control overhead.
3. Compile-inclusive final throughput: `N_final_generated / (T_setup + T_final)`.
4. Whole-request model throughput: `(N_reason_generated + N_final_generated) / T_request`.
5. Final document length in tokenizer tokens and bytes, alongside latency and validity.
6. Valid-document yield: `number of valid primary documents / total primary request seconds`, including failed/rejected requests in cost accounting.

`N_final_generated` counts actual newly generated model tokens across all calls/retries, including discarded work; it excludes copied prompt tokens and library-inserted punctuation/keys. Direct-logit decisions and inserted content get their own counters. Final document tokens divided by time may be shown as serialization/output throughput, but must not be labeled model tok/s. A filler is not automatically faster just because fewer sampled tokens are required.

In the warm-schema pass, retain compiled artifacts and reusable backend metadata, but create a fresh matcher, reset all request/KV state, and regenerate reasoning. Continue timing per-request parsing, cache lookup, initialization, and the entire generation path. Log cache keys/hits and compare cold versus warm setup costs explicitly.

Summarize median and p90 latency, tokens, and throughput by model/system, with valid-only and all-generated-attempt views kept distinct. Also show paired latency ratios on tuples where both systems return valid documents and their output lengths. These are system costs, not a claim that masking alone caused the difference.

## 9. Measuring remaining headroom

The headline is **valid delivered documents per planned request**, plotted against cold `T_request`, with support fraction and model identity visible. Add warm latency as a secondary view.

For every schema/model tuple, show each system's single-attempt success or failure. Report paired wins/losses against unconstrained generation, schema-by-system heatmaps, and failure counts for unsupported execution, reasoning boundary, truncation, invalid JSON, and original-schema violations. Break failures down by the actual validator keywords and instance paths.

Compute the observed oracle-selector ceiling: for the same schema/model/seed, whether **any** of the four primary outputs validates. The difference between each system and this observed union shows headroom available among the measured outputs. It is not a deployable selector or a bound on all possible generations. Also show how many schema/model tuples remain unsolved by every tested system in the single-attempt comparison.

Separate budget-limited failures from structural coverage failures. For the initial study, do not automatically add larger-budget reruns: the user requested one main attempt and one warm timing pass. A later, separately authorized extension could compare a matched block for all four systems at **8,192 reasoning and 8,192 final tokens**, subject to the model context limit. Preserve the original scores, seeds, and all intermediate failures. Any such extension must remain separate from the initial scores; no retries may silently improve reported accuracy. Persistent repetition is evidence against interpreting every truncation as insufficient budget.

Report required/potential/observed output depth and schema feature presence. A schema containing a conditional or optional branch does not prove the generated instance exercised it. Report feature-specific evidence only for exercised or targeted-probe constraints. Use schema-level resampling for descriptive uncertainty; this purposive 24-schema sample cannot establish population-wide significance.

## 10. Local preflight, GPU pilot, then full study

Before the full pilot, run a separately labeled integration smoke on one GH200 in `gh-dev`, at most 30 minutes: Qwen3-8B, task 35 (Snowplow), seed 0, unconstrained/XGrammar/llguidance, original 4,096-token phase budgets. This checks actual GPU generation and phase accounting; it is not a complete four-system pilot or a primary accuracy result. LMQL remains an integration gate until its upstream model connection is verified. The smoke uses `requirements-smoke.txt` and preserves all three raw outcomes, including failures.

1. **Local preflight:** verify 24 input hashes and all oracle witnesses; pin the dependency environment and any required LMQL compatibility patch; check token boundaries, cold-cache reset, work counters, library retry accounting, and mask behavior on CPU. Produce a complete dry-run cell manifest. Do not require all schemas to be supported.
2. **Boundary/interface smoke:** prove that reasoning receives no constraints and that final constraints/filling cannot start before the recorded boundary. Confirm each model retains the completed reasoning in its final interface. Verify boolean token assumptions, unused vocabulary IDs, aggregate budgets, and context checks in the filler integration.
3. **GPU pilot:** seed 0, all four systems on Qwen3-8B on Azure (10), Snowplow (35), TwinCAT (38), NVIDIA (40), and NetSimulyzer (44): **20 planned cold cells**, plus **four task-35 warm timing cells** when using `--pilot-warm`. The task-35 case exercises the LMQL translation path. A diagnostic pilot across all four pinned models has 80 cold plus 16 warm cells; it may be used to estimate whether the user's preferred four-model full study is practical. The default full cohort remains Qwen3-8B pending that estimate. Structural failures are outcomes; missing records, broken phase separation, or incorrect timing/work counters block scaling. Size and announce the allocation only after local preflight.
4. **Pilot verification on the Mac:** sync raw artifacts, verify inventories/hashes and every planned status, recompute scores locally, inspect representative timing traces and library calls, and estimate full runtime. Do not replace model failures with repaired outputs. Integration fixes require a new pilot ID.
5. **Full cohort:** run all 96 primary cells and the 96-row warm timing pass as new run IDs, with the frozen versions and settings. Persist stage/cell/token-count progress and finalize interrupted cells with explicit statuses. Keep raw GPU measurements on the remote host until verified synchronization to the Mac.
6. **Local analysis/publication:** derive all accuracy, coverage, timing summaries, and plots from synced raw artifacts. Publish direct links to each final output, reasoning trace, original schema, validation errors, configuration, and timing breakdown in the existing results viewer.

The earlier `schema_stress_pipeline` uses the old matrix and custom filler. It must not be invoked unchanged for this experiment. Implement the new runner/adapters and tests first; this specification does not claim a runnable new command already exists.

## 11. Required artifacts and completion checks

Each new run needs `run_manifest.json`, an append-only progress ledger, per-cell raw records, dependency/compatibility patch hashes, original/normalized schema hashes and edits, compiler diagnostics, token-boundary records, exact prompts/IDs, per-call token/work/retry counters, phase timings/cache state, final outputs, independent validation, `artifact_inventory.json`, and `SHA256SUMS`. Store derived analysis outside the raw inventory.

The study is complete when every planned cell has an auditable status; all delivered outputs have recomputed original-schema scores; cold timing includes backend/parser/compiler cost; filler work and fixed content are accounted separately; all main tables retain unsupported cases; and the final report presents validity, coverage, failure modes, and latency together.

Interpret runtime-mask evidence from the [local decoder comparison](../../results/20261109__decoder_mask_comparison/summary.json) as motivation and regression material, not as generated-output accuracy for this new cohort. A claimed improvement must be visible in actual returned documents and its measured cost.

## Current one-model RunPod execution

The user selected one model, all 24 schemas, all four configurations, one main attempt and one separate warm-cache timing pass, and subsequently allowed either H100 or A100. The queued four-model TACC job 1132858 was canceled by the user after the old SSH login expired. The old stopped H100 could not restart because its host lacked free GPU capacity. Its replacement uses one H100 80GB at the same $3.99/hour price and the quoted four-hour maximum; the maintained guard created pod `e7s1zplmjvih3i` and records its session deadline. Inactivity protection remains enabled and recognizes the actual structured-generation processes.

The RunPod pilot is `20261110T003612Z__structured_generation_headroom_pilot`: 20 cold cells across the five pilot schemas plus four task-35 warm cells. The full plan remains 96 cold main attempts plus 96 warm timing rows. `benchmarking.grammar_headroom.structured_generation_runpod_pipeline` monitors the existing pilot, pulls and verifies raw data on the Mac, recomputes conformance and timing summaries, and gates the full run on a conservative runtime estimate fitting the approved remaining session. It also checks that the remote measured implementation hashes have not changed since the pilot. It never extends the billing limit automatically and stops the pod after success, failure or the approved deadline, retaining disk when synchronization cannot finish.

The remote baseline sources are not resynced between pilot and full; independent local development of a new mechanism must not silently change the baseline cohort. The workflow ledger records the Mac monitor source hash. Pilot/warm/primary scores retain separate roles, and warm results never overwrite the main attempt.


### Pilot correction before the accepted cohort

The first RunPod pilot stopped after eight saved cells because an LMTP-wrapped request deadline was incorrectly classified as a runtime failure. The raw failed cohort and its GPU inventory were preserved and verified on the Mac; it is not an accepted pilot or a primary result. The adapter now recognizes an elapsed request deadline even when native LMTP wraps the exception. It also restores upstream LMQL's default 16-token generation chunks instead of the provisional single-token setting, while preserving all sampled/discarded-token, forward-work and inserted-token counts. Every streamed token is delivered exactly once, including short chunks and early EOS. Token observation also preserves partial work when a chunk is interrupted. No regex/grammar algorithm is replaced or repaired. These changes require a new pilot ID; the other three systems and all study budgets remain unchanged. Restarting within this session must retain its original absolute four-hour deadline, not start a new four-hour allowance.

Deployment diagnostic: on replacement pod `2pn4k0pyx5y93x`, 30 synchronous 4KB file writes took 0.022 seconds on local container disk versus 1.825 seconds on `/workspace` network storage. The dependency installation was therefore moved to `/root/structured-generation-env`; raw study results and model cache remain on persistent `/workspace`. The slow setup was interrupted before any measured requests and receives a new pilot ID. Dependency/setup duration remains separate from resident-model request latency. The original session deadline remains unchanged.

The replacement host's last Xet weight transfer stalled after four of five files completed. Its preallocated temporary blob did not match the expected content hash. Only that unfinished temporary file was discarded; completed pinned-revision weights were retained. Subsequent launches set `HF_HUB_DISABLE_XET=1` to use the standard HTTP downloader. This is a model-fetch/setup correction before any measured requests, not an output retry or decoder change.
