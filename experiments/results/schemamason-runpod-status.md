# SchemaMason RunPod status

**Complete: 960/960 cells. All four pods confirmed stopped. All 4,388 raw files and 7,956 source-file copies passed SHA-256 verification.**

Final report: [results](schemamason-20261208/analysis/results.md), [four-model panels](schemamason-20261208/analysis/four-model-headlines.png), [per-cell CSV](schemamason-20261208/analysis/scheduled-cells.csv), [session closure](schemamason-20261208/analysis/session-closure.json).

Estimated compute: $6.14 plus storage, below the $15.60 compute cap. Every pod stopped within three hours.

Updated: 2026-12-09T02:41:39.671367+00:00

Four separate Secure Cloud L40S pods, one pinned model per pod. Approved cap: three hours per pod and $15.60 compute plus storage. Live confirmed price: $1.09/GPU-hour. All guards remain enabled; independent launchd profiles run every 20 seconds with 10740-second stop deadlines. Worker generation deadlines are 180 seconds earlier.

| Model | Pod ID | Status | Scheduled cells | Smoke | Synced local results | Confirmed stop |
|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B | asrr952rbfo6dm | EXITED | 240/240 results; 240 reserved | True | /Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-20261208/raw/asrr952rbfo6dm/__remote_paths/workspace/schemamason/results | Yes, API EXITED; SHA-256 verified |
| Qwen/Qwen3-14B | q9uo98ox5mkz9x | Not listed; last confirmed EXITED | 240/240 results; 240 reserved | True | /Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-20261208/raw/q9uo98ox5mkz9x/__remote_paths/workspace/schemamason/results | Yes, API EXITED; SHA-256 verified |
| mistralai/Mistral-7B-Instruct-v0.3 | g3fu5nvpr60tf8 | EXITED | 240/240 results; 240 reserved | True | /Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-20261208/raw/g3fu5nvpr60tf8/__remote_paths/workspace/schemamason/results | Yes, API EXITED; SHA-256 verified |
| mistralai/Mistral-Nemo-Instruct-2407 | xl4s9y49nma7n8 | Not listed; last confirmed EXITED | 240/240 results; 240 reserved | True | /Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research/experiments/results/schemamason-20261208/raw/xl4s9y49nma7n8/__remote_paths/workspace/schemamason/results | Yes, API EXITED; SHA-256 verified |

## Current progress and blockers

- Qwen3-14B has recorded CUDA out-of-memory outcomes for three long-document tasks in the whole-document baselines; these remain outcomes with no retries.
- Preliminary automatic results show strong SchemaMason schema validity, mixed factual accuracy, and generally longer paired successful latency. Semantic review flags remain unresolved, separate from confirmed factual failures. Final report: `experiments/results/schemamason-20261208/analysis/`; all raw copies verified.

- **Qwen/Qwen3-8B**: {"completed": 240, "reserved": 240, "exit": {"exit_code": 0, "stage": "complete", "finished_at": 1796783098.808416}, "smoke": {"checks": {"baseline_prompt_ids_equal": true, "all_schema_valid": true, "synthetic_facts": true, "trace_every_output_position": true, "direct_timing_windows": true, "forced_paths_exercised": true, "vanilla_zero_mass": true, "greedy_no_reasoning": true, "scorer_policy": true, "pinned_software": true, "strict_determinism": true, "trace_probe_same_tokens": true}, "passed": true, "scope": "Synthetic smoke only; no scheduled cell attempted", "finished_at": 1796778113.8873646}, "worker.log": ["STAGE comparison 240/240 B-kb_47_Normalized llguidance", "Baseline sampled tokens: 128", "RESULT 240/240 B-kb_47_Normalized llguidance valid_completion semantic=False", "STAGE complete Qwen/Qwen3-8B"], "setup-launch.log": ["STAGE 2026-12-09T00:57:57Z setup-complete", "Compiler: /workspace/schemamason/source/implementation/_build/default/compiler/compile.exe", "Runtime: /workspace/schemamason/source/implementation/build-linux/schema-runtime", "Next: SchemaMason synthetic smoke and telemetry gate before scheduled cells."]}
- **Qwen/Qwen3-14B**: {"completed": 240, "reserved": 240, "exit": {"exit_code": 0, "stage": "complete", "finished_at": 1796782009.5641913}, "smoke": {"checks": {"baseline_prompt_ids_equal": true, "all_schema_valid": true, "synthetic_facts": true, "trace_every_output_position": true, "direct_timing_windows": true, "forced_paths_exercised": true, "vanilla_zero_mass": true, "greedy_no_reasoning": true, "scorer_policy": true, "pinned_software": true, "strict_determinism": true, "trace_probe_same_tokens": true}, "passed": true, "scope": "Synthetic smoke only; no scheduled cell attempted", "finished_at": 1796778238.6225755}, "worker.log": ["STAGE comparison 240/240 B-kb_47_Normalized llguidance", "Baseline sampled tokens: 128", "RESULT 240/240 B-kb_47_Normalized llguidance valid_completion semantic=True", "STAGE complete Qwen/Qwen3-14B"]}
- **mistralai/Mistral-7B-Instruct-v0.3**: {"completed": 240, "reserved": 240, "exit": {"exit_code": 0, "stage": "complete", "finished_at": 1796783897.1107404}, "smoke": {"checks": {"baseline_prompt_ids_equal": true, "all_schema_valid": true, "synthetic_facts": false, "trace_every_output_position": true, "direct_timing_windows": true, "forced_paths_exercised": true, "vanilla_zero_mass": true, "greedy_no_reasoning": true, "scorer_policy": true, "pinned_software": true, "strict_determinism": true, "trace_probe_same_tokens": true}, "gate_checks": {"baseline_prompt_ids_equal": true, "all_schema_valid": true, "trace_every_output_position": true, "direct_timing_windows": true, "forced_paths_exercised": true, "vanilla_zero_mass": true, "greedy_no_reasoning": true, "scorer_policy": true, "pinned_software": true, "strict_determinism": true, "trace_probe_same_tokens": true}, "passed": true, "scope": "Synthetic smoke only; no scheduled cell attempted", "finished_at": 1796778522.9208927}, "worker.log": ["STAGE comparison 240/240 B-kb_47_Normalized llguidance", "Baseline sampled tokens: 128", "RESULT 240/240 B-kb_47_Normalized llguidance valid_completion semantic=False", "STAGE complete mistralai/Mistral-7B-Instruct-v0.3"]}
- **mistralai/Mistral-Nemo-Instruct-2407**: {"completed": 240, "reserved": 240, "exit": {"exit_code": 0, "stage": "complete", "finished_at": 1796781152.7535157}, "smoke": {"checks": {"baseline_prompt_ids_equal": true, "all_schema_valid": true, "synthetic_facts": true, "trace_every_output_position": true, "direct_timing_windows": true, "forced_paths_exercised": true, "vanilla_zero_mass": true, "greedy_no_reasoning": true, "scorer_policy": true, "pinned_software": true, "strict_determinism": true, "trace_probe_same_tokens": true}, "passed": true, "scope": "Synthetic smoke only; no scheduled cell attempted", "finished_at": 1796778105.8775337}, "worker.log": ["STAGE comparison 240/240 B-kb_47_Normalized llguidance", "Baseline sampled tokens: 128", "RESULT 240/240 B-kb_47_Normalized llguidance valid_completion semantic=False", "STAGE complete mistralai/Mistral-Nemo-Instruct-2407"]}

## Verified preflight

- Existing inventory had seven older pods, all EXITED; no duplicate SchemaMason run.
- Four interactive CREATE confirmations used the maintained lifecycle guard. Each profile has isolated state, lock, log, and deadline. Mock API deadline enforcement passed for all four states; loaded schedules returned exit 0.
- Task SHA-256: `2a2669c5cfb0a260903434c94666a297b1413b666fb97fcb7680ff8740f65843`. Split SHA-256: `731e74dba6d945a6a353a1f0210fc6e42509d06376c6fbe495373fb79d74dc89`.
- Base image: `runpod/pytorch@sha256:cb154fcca15d1d6ce858cfa672b76505e30861ef981d28ec94bd44168767d853`. Runtime upgrade verified first on Qwen3-8B: torch 2.9.0+cu128, transformers 4.57.1, xgrammar 0.2.8, llguidance 1.9.1.
- Strict BF16 CUDA kernel test passed first on Qwen3-8B. Native build and model-specific synthetic four-arm smoke gates precede every full 240-cell worker. Synthetic smoke attempts are disjoint from scheduled cells.
- Config: `/tmp/schemamason-experimental-configuration.md`; four-pod user override applied. BF16, strict determinism, greedy, seed 0, reasoning disabled, one attempt per scheduled cell.
- The initial Qwen3-8B synthetic fixture had an input-envelope error before generation; its failed artifacts are retained under `smoke-fixture-v1`. The corrected synthetic smoke passed before any scheduled cells. No scheduled cell is retried.
- First Mistral-Nemo full-run traces were checked on the Mac: settings, scorer, baseline prompt equality and per-position coverage passed.
- Mistral-7B synthetic smoke exposed SentencePiece-added leading spaces that prevented XGrammar forced-span use. Fixed exact-byte suffix tokenization in commit `9fadaf2e3` and deployed only to Mistral-7B before scheduled cells; its frozen source hash records that difference. The other three models had already passed forced-span smoke and retain their original frozen workers. The constructor is unchanged. Old Mistral smoke remains under `smoke-tokenizer-v1`. Synthetic factual accuracy is recorded but is not an infrastructure gate; this does not repair or retry any scheduled output.
- The maintained guard automatically deletes stopped pods after 1800 seconds; Nemo was auto-deleted at 2026-12-09T02:22:57Z after its verified sync and confirmed stop. Its raw and source copies remain on the Mac.
- Raw results stay remote until synced. Per-worker `source-sha256.json` records the actual checkout, including pre-existing uncommitted changes.
- Launch scripts: `scripts/setup_schemamason_runpod.sh`, `scripts/run_schemamason_runpod.sh`. Profiles: `~/.runpod_idle_guard/schemamason-20261208-{qwen8b,qwen14b,mistral7b,mistralnemo}.env`.
- Stop each completed/failed worker using the maintained guard `--stop`, which syncs and verifies before stopping. Hash verification of raw artifacts must be recorded before final analysis. No destructive termination requested.

## Final lifecycle verification

- API confirmed EXITED for every pod. Nemo auto-deleted at 02:22:57 UTC and Qwen14B at 02:37:51 UTC under the maintained 1800-second stopped-pod cleanup policy; both are now absent from inventory. Their verified Mac copies remain available.
- Qwen8B and Mistral7B are stopped and remain under the enabled guard for scheduled cleanup. Final non-destructive guard checks passed after reconciliation.
- A scheduled probe overlapped the final Mistral7B manual stop and overwrote its local stop timestamp. Commit `c14e3b403` makes manual stops acquire the same lock as scheduled checks; nine guard tests passed. The stop record was restored under that lock using confirmed API EXITED and the passing raw verification timestamp. Before/after records are in `schemamason-20261208/control/mistral7b-state-*.txt`.
- One redundant periodic sync attempted after Mistral7B was already stopped and received connection refused. Its preceding complete sync and SHA-256 verification had passed; no artifacts were lost.
- Independent schema validation agreed on 960/960 records. Trace audit covered 6,529 calls, 179,216 output positions, and 504 baseline prompt-pair comparisons with zero issues.
- No GPU jobs remain active. Automatic semantic review cases remain unresolved and are explicitly reported; no adjudicated accuracy claims are made.

## Failure and latency diagnostics

- Expanded local website: http://127.0.0.1:8771/schemamason-results
- `schemamason-20261208/analysis/diagnostics.json`: all 960 cells, exclusive schema outcomes, direct warm/cold windows, means/medians/P95 with explicit cohorts, and component timers.
- `schemamason-20261208/analysis/details/`: one inspection record per cell with original schema/input, returned versus partial output, independent validation errors, and per-call evidence.
- `schemamason-20261208/analysis/presentation-figures.zip`: 25 diagnostic figures as PNG/SVG plus the earlier headline graph, data CSV, and plan.
- `schemamason-20261208/analysis/diagnosis-and-plan.md`: measured failure mechanisms, conformance claim limits, and prioritized actions with acceptance criteria. No additional GPU cells were run.

## Completion-contract audit — December 8 Central

The required contract is request acceptance implies bounded termination and a
schema-conformant serialized document, under explicit backend-progress assumptions.
This contract is **not established** by the original run: 227 valid completions,
four compiler rejections, eight context exhaustions and one timeout. The original
runner bypasses whole-request admission (`context_mode=None`); the existing static
certificate covers a different prompt backend, not frozen deterministic-local-v3.
Changing prompts or silently reclassifying failures is not an acceptable repair.

The timeout B-kb_859_Normalized completed 252 field answers and was generating the
253rd at the 300-second cutoff. This demonstrates observed progress, not a theorem
of termination or a hard latency bound. The eight requested corrected reruns have
not started. No new billed pod has been provisioned for this repair.

Fixed a separate postcondition gap: strictly parse and independently validate the
serialized JSON returned to callers, not only the runtime's internal value.
Malformed JSON, duplicate keys and schema-invalid serialized documents cannot
report success. 41 targeted CPU tests passed; no GPU or formal-proof claim.

Local audit: `experiments/results/schemamason-20261208/analysis/completion-contract-audit.json`.
Website remediation plan updated. Remaining: implement and validate the exact v3
all-path admission envelope, audit global feasibility/progress, then rerun the
eight authorized cases without overwriting original measurements.

## Prompt-preserving operational performance work — December 8 Central

On common all-method schema-valid tasks, mean request time is 25–32% above
XGrammar; Mistral's all-task mean additionally includes the eight context failures
and timeout. Mask host timing includes IPC/transfers/diagnostics/synchronization,
not just native constraint computation. Existing document KV reuse is preserved.

Implemented host-side LocalAnswerEngine mask fingerprint/cardinality/EOS metrics
before the single GPU upload, removing the mask download and Python boolean-list
conversion. Reuse one argmax for diagnostics. No prompt, ordering, effective mask,
removed-mass formula, precision or decoding setting change. 27 targeted CPU tests
passed; exact GPU trajectory equivalence and latency benefit are not yet measured.
No new GPU pod provisioned; eight-case correctness rerun still outstanding.
Audit: `experiments/results/schemamason-20261208/analysis/operational-performance-audit.json`.

## Additional prompt-preserving optimizations — December 8 Central

Commits 3c0e2c82a and 836701bfc remove scalar-mask tensor copies/repeated
diagnostic reductions and add compact native mask transport for both local answers
and fieldwise records. Older callers retain boolean-array responses; the client
also accepts older frozen runtimes. No prompt sequence or mask semantics changed.
Native runtime rebuilt; 46 targeted tests passed, comparing both transport formats
at actual scripted token states, including fieldwise unique records. Scalar tests
rechecked after adding fingerprint assertion: 13 passed (overlap, not extra cases).

CPU component benchmark, 131072 entries: 767720→32818 payload bytes; median
decode/construction/hash 6.37→0.10 ms. Excludes native computation/encoding, IPC and
GPU, so this is NOT an end-to-end speedup. Raw local artifact:
`experiments/results/schemamason-20261208/analysis/mask-transport-cpu-benchmark.json`.
No new billed session started. Original GPU results unchanged; context-admission
repair and the authorized eight-case corrected rerun remain outstanding.

## Reusable schema preparation and semantic review — December 8 Central

User prefers extra schema compilation/preparation work when it reduces runtime.
Commit f60045a34 moves schema-wide literal/index descriptions and inventories out
of repeated model calls; restored once on disk load and reused across documents.
Dynamic menus/exclusions and prompts unchanged. 24 targeted tests passed, including
exact resident/disk token and diagnostic equivalence with codec builders disabled
during generation. Retains inventory memory per schema; GPU speedup unmeasured.

Opened http://127.0.0.1:8771/schemamason-report/semantic-review.html and added a link
from the failure/latency dashboard. Reviewed all 55 semantic-unscored cells: 25
passes, 21 failures, 9 rubric-ambiguous (M-eval-462's undefined `required` field).
SchemaMason subset: 18 cells, 8 passes, 7 failures, 3 rubric-ambiguous. All methods
use the same analyst criteria. Another 75 cells already fail the original rubric
and remain failures; their additional flags were not fully re-adjudicated. This is
a flagged-issue overlay retaining other automated checks, not a fresh full rescore.
Original schema outcomes and raw scores unchanged. Local evidence and judgments:
`experiments/results/schemamason-20261208/analysis/semantic-review.json`.
UI verified 55 rows, all 16 model/method summaries, 75 existing failures, and an
18-row SchemaMason filter. Includes source, output, schema and reason per verdict.
No new GPU pod provisioned; context admission repair/eight-case rerun outstanding.

## User-approved rubric decision applied — December 8 Central

User explicitly directed that all nine ambiguous M-eval-462 outputs pass. Applied
that decision plus the prior source-review verdicts to current derived reports.
All 55 review-only cases now resolve to 34 passes and 21 failures; nine passes
have user_rubric_override provenance. No tasks excluded or model outputs rerun.
Original automated summary/CSV/report/figure retained under analysis/original-automatic/.
Raw model scores and artifacts unchanged; 55 detail views gain a separate
semantic_adjudication field. Existing 75 already-failing flagged cases stay failures.

Across 240 scheduled cells/method, current schema / semantic / joint counts:
- SchemaMason: 227 / 147 / 147 (semantic 61.3%, previously 136 passes).
- XGrammar: 211 / 143 / 143 (semantic 59.6%, previously 136 passes).
- llguidance: 123 / 82 / 82 (semantic 34.2%, previously 76 passes).
- Unconstrained: 222 / 180 / 179 (semantic 75.0%, joint 74.6%).
SchemaMason joint passes per 60: Qwen8 45, Qwen14 42, Mistral7 26, Nemo 34.
Schema counts and measured latencies unchanged; paired joint-success cohorts
recomputed because semantic membership changed. This is not a runtime speedup.

Updated and browser-verified main dashboard, review page, M-eval-462 page, headline
PNG/SVG, summary.json, scheduled-cells.csv, results.md and presentation-figures.zip.
Checks: 960 rows; 55 adjudications; exactly nine overrides; unchanged schema counts;
joint = schema AND semantics for every row. Main UI shows all 16 cohorts and the
correct 240-cell aggregates. Opened /schemamason-results#semantic for the user.
No new GPU resources provisioned. Context admission repair and eight-case rerun
remain outstanding, independently of this scoring decision.

## December 8 handoff: saved results and context-admission repair

Easy-access folder: `/Users/tejguntuku/Desktop/SchemaMason Results - 2026-12-08`. Contains all PNG/SVG figures, 960-cell CSV, adjudicated reports, user-override provenance and the local website shortcut. Raw GPU artifacts remain at `experiments/results/schemamason-20261208/raw/`; none were modified. Four pods remain stopped/deleted as previously confirmed; no new pod was provisioned.

Resident semantic generation now defaults to preserved-v3/v4 context admission. Eight historical Mistral overflow configurations all reject before generation with the pinned tokenizer and original policy/window. CPU-only evidence: `experiments/results/schemamason-context-admission-20261208/summary.json`. Bounds are very conservative, not minimum required context. Original 960 outcomes and latency graphs remain unchanged; these refusals are not GPU successes.

Explanations: `experiments/results/schemamason-20261208/analysis/handoff/` contains AOT cause/fix, semantic versus compiler rejections, and all four operational optimizations with CPU measurements and GPU limitations. Remaining work: tighter bounds/coverage audit, universal completion proof, matched post-optimization GPU validation. Low-level uncertified reproduction mode remains available (context_mode=None); only supported request admission may be advertised as certified.

## December 8 — CPU adversarial check complete; no new GPU session

All eight historical Mistral overflow configurations and the timeout configuration reject AOT using the actual pinned tokenizer/vocabulary and production generation entry point, with zero selector calls. An admitted control terminates under EOS resistance in 15 tokens. 56 targeted tests pass. All original pods remain stopped/deleted as previously confirmed; no new provisioning.

Results: `experiments/results/schemamason-adversarial-termination-v3-20261208/`; easy copy: `/Users/tejguntuku/Desktop/SchemaMason Results - 2026-12-08/Adversarial Termination Evidence/`. Report explains the conservative refusal, two earlier rejected-control development checks, and the remaining universal termination proof obligation. Original GPU metrics remain immutable.

## Paired performance pilot — active December 8

Pod **2wsht7gif0k1rr**, Secure Cloud, one L40S, Mistral Nemo pinned at 04d8a90549d23fc6bd7f642064003592df51e9b3. Quoted $1.09/GPU-hour; one-hour hard deadline 2026-12-09 00:52:45 America/Chicago. Dedicated maintained guard profile `~/.runpod_idle_guard/schemamason-perf-20261208.env`, 20-second launchd cadence; interactive CREATE confirmed. Initial endpoint provisioning in progress; scheduler initially reports no SSH endpoint, not a disabled guard.

Frozen pilot manifest/selection: `experiments/specs/schemamason_performance_pilot/`. Six original tasks: B-sp_266_Normalized, M-eval-042, M-eval-052, M-eval-140, M-eval-277, M-eval-283. Two implementations, two true end-to-end regimes through validation, five timed repetitions each =120 measured requests plus separate smoke/warm-ups. Control reverses only four optimization commits; both retain corrected admission. Extend variable pairs to ten if CV >10%, within the hard deadline. Full rerun conditional on correctness, identical trajectories and repeatable speedup, with cost checked against authorized ceiling.

Local raw destination: `experiments/results/schemamason-performance-20261208/raw/`. No new performance result yet.

Pilot setup follow-up: pod endpoint resolved, confirmed actual price $1.09/h and guard exit0 with deadline intact. Both Release native builds and CUDA kernel smoke passed. Model weights downloaded at the pinned revision. Source hashes and identical compiler binaries verified remotely. Setup checksum glob accidentally included a directory; explicit binary verification corrected bookkeeping (`setup-verification.json`), preserving the original wrapper exit log. Paired control/optimized GPU smoke now running; measured repetitions have not started.

Pilot smoke gate passed on Mac: 16 synced files verified against GPU SHA256 inventory; four smoke requests are valid and have exactly identical prompt/output token sequences across both versions and regimes. Packaging correction added the untracked original tasks.json identically to both source archives (`manifest-spec-fix.json`); initial failed startup is preserved, no measured retry. Started the 120 measured requests on pod 2wsht7gif0k1rr, five alternating version blocks. New raw destination above; first results pending. Hard deadline unchanged.

Full-suite CPU coverage audit completed (240 task/model checks): Qwen8, Qwen14 and Mistral7 each have 59 context refusals +1 structural compiler rejection, zero admitted tasks. Nemo:14 admitted,45 context refusals,1 compiler rejection. Evidence: `experiments/results/schemamason-performance-20261208/full-suite-admission.json` (byte-reference preparation, actual pinned tokenizers). This is a serious practical admission-coverage limitation; a successful six-task speed pilot alone does not establish readiness for a meaningful full four-model rerun. Continue the authorized matched pilot; do not count refusals as faster successful completions.

Timing stability protocol clarified: five repetitions per task/version/regime, unscored warm-up per block, alternating version order and rotating task order; extend both versions of variable task pairs to ten if CV exceeds10%, within the current deadline. End-to-end includes independent final validation; compilation cache disabled in compile-included regime. All original raw results remain untouched. Historical full five-repeat/two-regime projection is ~43.94 GPU-hours / $47.89 compute at $1.09, excluding setup/storage and changes in admission coverage; this exceeds the earlier $15.60 ceiling, so no automatic full-scale provisioning under that ceiling. Projection saved in the pilot results folder.

## Performance pilot final — December 9, 00:25 Central

**Pod 2wsht7gif0k1rr confirmed EXITED.** Guard remains loaded, last exit0,20-second cadence. Final lifecycle sync: source diff0 and result diff0. Estimated compute$0.59 plus storage. No full rerun provisioned.

Nemo progress120/120 measured requests complete (five repeats in both compile-included and precompiled regimes, both implementations). All schema-valid, identical prompt/output tokens and serialized outputs across all repetitions/regimes/versions. Maximum cell CV2.35%; no extra repeats needed. Mean end-to-end compile-included8.118→7.909s; precompiled4.649→4.426s. Median task-level precompiled speedup2.9% is below the declared5% full-run gate. Admission coverage and ~$48 projected full-run cost are separate scaling blockers.

316 raw files verified against GPU SHA256 inventory. Local raw: `experiments/results/schemamason-performance-20261208/raw/2wsht7gif0k1rr/__remote_paths/workspace/schemamason-perf/results/`. Report, per-task means/medians, component timings and every observation: `experiments/results/schemamason-performance-20261208/analysis/`. Website: http://127.0.0.1:8771/schemamason-report/performance-pilot/index.html . Desktop: `/Users/tejguntuku/Desktop/SchemaMason Results - 2026-12-08/GPU Performance Pilot/`, including verified ZIP. Original960-cell experiment remains unchanged.

## December 9 — prepared admission runtime optimization

Moved schema/profile/context-envelope construction and immutable artifact hash-prefix work into prepared-handle construction and disk load. Request-specific bounds, counters and certificate hashes retain exact baseline behavior. 70 targeted regressions pass. CPU benchmark: six frozen tasks × Nemo/Mistral7 pinned tokenizers × five alternating pairs; all certificates identical to aedd5f73c. Local admission mean Nemo 180.42→0.50ms, Mistral7 110.46→0.50ms. These are CPU admission measurements, not GPU end-to-end gains. Evidence: `experiments/results/schemamason-admission-reuse-20261209/`. No new GPU resources; original experiment untouched. Conservative admission coverage and formal proof remain unresolved; broader gates3/7. Next: local-hole setup/transport, then matched GPU validation.

## December 9 — prepared local vocabulary serialization

Moved immutable local vocabulary conversion/serialization into prepared-handle construction/load, preserving exact protocol bytes and per-document native validation. Actual pinned Nemo vocabulary (131072 tokens), five alternating CPU pairs: mean1056.08→1.20ms; preparation1.087s, retained prefix3.625MB. This excludes native transfer/registration and is not GPU end-to-end evidence. 25 targeted +18 additional tests pass. Broader map suite has10 failure records across15 tests; all reproduce with the previous adapter, outside the prepared path. Map behavior remains unresolved. Evidence: `experiments/results/schemamason-vocabulary-reuse-20261209/`; Desktop copy: `SchemaMason Results - 2026-12-08/Prepared Vocabulary Optimization/`. No new GPU session; prior stop confirmation unchanged. Prompts, outputs and mask diagnostics match on resident/disk-loaded regression paths. Gates3/7 unchanged; next matched GPU timing, with existing admission-coverage blockers retained.

## December 9 — termination stress, admission coverage, new GPU validation

New session authorized up to four GPUs below$5/hour total; starting one Secure A40 48GB at verified$0.59/hour. RTX6000Ada create attempt failed due to unavailable capacity; no pod was created for that attempt. Active pod **ubm0odyd1o6z88**, created07:58:08UTC (01:58:08Central), hard deadline10:58:08UTC (04:58:08Central). Dedicated maintained guard `schemamason-final-validation-20261209.env`, launchd20-second cadence, deadline1796813888, last exit0. Interactive CREATE used. No other running pods found; unrelated EXITED pods untouched.

Nemo paired validation: six frozen tasks×two versions×two end-to-end regimes×five repeats=120 measured requests, after four GPU smoke cells. Control aedd5f73c versus optimized5a16c13b9; same native source, original v3 prompts and AOT bounds. BF16/strict deterministic/greedy/seed0/reasoningoff/one attempt. Currently bootstrap,0/120 measured. Expected local raw: `experiments/results/schemamason-final-validation-20261209/raw/ubm0odyd1o6z88/`. Stop not yet requested: pod active.

CPU work in parallel: branch-aware admission envelope (no prompt/mask change), full240-task/model coverage audit, and production-mask termination stress on16 bounded feature fixtures×four adversaries×two actual pinned tokenizers, plus original8context failures/timeout admissions. Results paths `experiments/results/schemamason-admission-coverage-v4-20261209/` and `experiments/results/schemamason-termination-stress-20261209/`. No new correctness claim until results reviewed.

## December 9 — termination stress and admission v4

444 admitted executions terminated schema-valid;0 execution failures/timeouts.188 normal-window real-tokenizer runs across four pins,64 explicitly large-window Mistral diagnostics,192 generated-schema/reference-byte runs. Real cohort separately88 context refusals and4 unsupported preparations; all original8overflow+1timeout configurations refuse before execution on all four pins.77 focused regressions pass; recorded traces fit envelope/context/hole bounds. Finite evidence, not proof or semantic scoring. Two harness-only startup failures preserved with corrected separate runs.

Admission v4 bounds mutually exclusive instruction branches by max and omits non-rendered category constraint paragraphs, without prompt/mask changes. Full240-case CPU audit Nemo18/60 admitted (previous14); other three models still0/60. Conservative coverage remains a major blocker. Evidence `experiments/results/schemamason-termination-audit-20261209/REPORT.md`; raw cohort directories linked there. GPU ubm0odyd1o6z88 remains active on guarded A40$0.59/h, deadline04:58Central; setup recovering a build-cleanup error, no measured cells yet. Separate frozen speed pair retains admission v3.

GPU smoke passed:4/4 schema-valid, exact paired output/prompt IDs/output IDs/mask diagnostics/semantic scores;16 files SHA256verified on Mac (`schemamason-final-validation-20261209/smoke-verification.json`). Started120 measured cells, five paired repetitions. Setup corrected archive ownership handling and a transient dune-clean directory-removal failure; original setup logs retained, repaired build/CUDA checks passed. No measured retry. Podubm0odyd1o6z88 active, guard/deadline unchanged.

## December 9 — full production hole-limit adversaries

Four more actual-Mistral runs at original4096-byte holes/32768-token context all reach4096 serialized bytes and4097 selected tokens including EOS, then terminate schema-valid. Extension/whitespace preferences on unbounded strings and ^a*b$; required suffix retained. Total admitted stress executions448, zero failures/timeouts. Evidence `experiments/results/schemamason-full-hole-stress-20261209/`; updated audit report/figures/Desktop copy. GPU paired study continues on guarded podubm0odyd1o6z88; completed first24 measured rows all valid with exact paired semantic/trajectory/mask equality. Final repeated timings pending.

Progress 2026-12-09T02:36:09-06:00: GPU77/120 measured rows complete, three full paired repetitions done; no observed execution failure. Last local exact check covered48 rows/24 pairs, subsequent remote rows report valid completion. Guard still active, unchanged04:58Central deadline. Planned separate36-request check across18 Nemo tasks admitted by v4, after timing study. Podnot stopped yet.

Five repetitions complete:120/120 valid;280 measurement files SHA256verified on Mac. All60 pairs have exactly equal outputs, prompt/output tokens, mask diagnostics and semantic scores; outputs also stable across repetitions/regimes. Primary median per-task precompiled speedup1.1798× (paired-task95% interval1.1446–1.6766). Compilation-inclusive variability exceeds10% for B-sp_266_Normalized and M-eval-052, so started40 additional requests (repetitions5–9 for both tasks/versions/regimes), preserving the first120. `analysis-five/` and `five-repetition-verification.json` retain this checkpoint. Podactive/guarddeadline unchanged; coverage-v4 check remains next, then stop.

Final paired study:160/160 schema-valid;400 measurement files SHA256verified locally. All80 pairs exact output/prompt IDs/output IDs/mask diagnostics equal; semantic_score is explicitly not_scored, not a fresh rubric score. Task-balanced precompiled mean7.2406→5.6504s (22.0% lower); compile-included14.4295→15.1206s (4.8% higher). Median task-level runtime speedup1.1798×, six-task bootstrap95%1.1114–1.6772. M-eval-052 cold-control CV10.139% afterten, so strict performance gate remainsfalse; no observations discarded. Report `schemamason-final-validation-20261209/analysis/`. Started separate18-task/36-request admission-v4 GPU check; same guarded podactive, deadlineunchanged.

## December 9 — final validation complete, pod stopped

Pod **ubm0odyd1o6z88 confirmed EXITED** via maintained guard after stop at09:17:05UTC (03:17:05Central). Guard source/results sync verified zero remaining differences. Guard remains enabled; stopped-pod cleanup after1800seconds. Approximate compute$0.78 plus storage, oneA40$0.59/h. No other pods started.

Nemo160/160 matched timing requests plus36/36 admission-v4 requests and4/4 smoke cells all schema-valid. Coverage check spans18tasks; outputs/tokens/maskdiagnostics equal acrossregimes and all12 overlappingv3 task/regime pairs. No new rubric scoring. CPUtermination448/448 admitted executionsvalid;77 focused regressionspass. Admission remains18/60 Nemo and0/60 otherthreeprofiles; not universal coverage/proof. M052coldcontrolCV10.139% prevents strictfull-rungate; full960rerunnotstarted.

Rawlocal: `experiments/results/schemamason-final-validation-20261209/raw/ubm0odyd1o6z88/__remote_paths/workspace/schemamason-final/results/`. Reports/figures: `experiments/results/schemamason-final-validation-20261209/analysis/`. Website: http://127.0.0.1:8771/schemamason-report/final-validation/index.html . Desktop: `/Users/tejguntuku/Desktop/SchemaMason Results - 2026-12-08/GPU Runtime Validation/`. Stopconfirmation: `schemamason-final-validation-20261209/confirmed-stop.json`. Original960-cellresults/adjudicationsunchanged.

Presentation clarification: original SchemaMason schema validity remains Qwen8B59/60, Qwen14B59/60, Mistral7B50/60, Nemo59/60 (227/240). Later admission-v4 counts (18/60 Nemo,0/60 others) are a separate worst-case configuration audit, not original model outcomes. Both website pages now distinguish these cohorts. Do not combine original benchmark outcomes with a universal reject-or-terminate claim, or extrapolate six-task Nemo timing gains to all models. Pod remains confirmed stopped.


## Token-policy CPU checkpoint — 2026-12-09

Implemented explicit tokenizer-linked hole token budgets, EOS reservation, strict preserved-context admission with configurable token headroom, and pre-tokenized framed prompts for fully static plans. Pinned Mistral scalar and collection adversaries both terminated with schema-valid JSON at 32 tokens per hole; strict boundary rejected before generation. Evidence: `experiments/results/schemamason-token-policy-20261209/`; contract and limitations: `docs/optimization/TOKEN_COMPLETION_CONTRACT.md`. This is a separate policy cohort; original benchmark numbers are unchanged. No GPU provisioned for this work. Last confirmed pod `ubm0odyd1o6z88` remains recorded EXITED; no new live status query was needed for this CPU work. Full-task coverage, original-eight token-policy rerun, and large-budget compilation scaling remain unvalidated.


## Final token-policy run — 2026-12-09 06:34 Central

Launching a new four-model/four-arm cohort with `max_hole_tokens=4096` including EOS, context headroom 8, BF16, strict greedy seed 0, one attempt/cell and both direct timing windows. All four model smoke gates must pass before release of the 960 scheduled cells. CPU admission audits are running for all four pins.

| Model | Pod | GPU | Compute/hour | Progress | Confirmed stopped |
|---|---|---|---|---|---|
| Qwen3-8B | g062ryeblzvrhh | L40 | $0.82 | bootstrap; 0/240 | No, RUNNING |
| Qwen3-14B | u28tr7do00zr0b | L40S | $1.09 | bootstrap; 0/240 | No, RUNNING |
| Mistral-7B | 3hqxf2erwpgr2z | L40S | $1.09 | bootstrap; 0/240 | No, RUNNING |
| Mistral-Nemo | kl5i5de4wo8n2i | A40 | $0.59 | bootstrap; 0/240 | No, RUNNING |

Stock changed during provisioning: first L40 accepted, second L40 rejected; two L40S accepted, third L40S rejected. No duplicate live runs found. Four dedicated maintained guards loaded with separate profiles/state, 60-second cadence, successful exits, and 10,740-second hard session limits (one minute below three hours). Current confirmed active spend $3.00/hour compute.

Run root: `experiments/results/schemamason-final-token-20261209/`. Raw sync roots: `raw/qwen8b`, `raw/qwen14b`, `raw/mistral7b`, `raw/mistralnemo` beneath that directory. No raw measurements yet. Remote results: `/workspace/schemamason-final-token/results`. Source manifest frozen locally. Hardware differs across models; compare arms within each model/GPU only.

Final allocation confirmed 06:37 Central: all four pods RUNNING, $3.59/hour compute, maximum $10.77 for three hours each plus storage. Per-pod deadlines and guard profiles: `experiments/results/schemamason-final-token-20261209/pods.json`. Fourth pod A40 became available on a fresh catalog check. All full-run release gates remain closed during setup.


## Final launch interruption — 2026-12-09 06:46 Central

**All four pods confirmed EXITED; compute billing stopped. Zero of 960 scheduled cells released.** Nemo setup failed at `dune clean`: mounted filesystem returned `rmdir(_build): Directory not empty`. The smoke-gate monitor stopped all peers, synced logs/results, and preserved disks. Mistral7 GPU smoke passed every operational gate, including token-policy admission, hole token caps, valid JSON across all four arms, direct timing windows, strict settings, prompt equality and trace coverage. Its synthetic factual check was false and remains visible; it was never a scheduled semantic trial.

Removed the unnecessary cleanup command: the deployment already excludes Mac build caches, and incremental dune build avoids the failing mounted-directory deletion. Attempting to resume the same Nemo pod returned HTTP400: not enough free GPUs on its host. Live Secure catalog currently shows no L40/L40S/A40 stock. No replacement resources provisioned; original deadlines remain the cap. Qwen14 final sync changed during shutdown, so its disk is retained for recovery; other guard syncs reported zero diffs. Per-pod initial-stop records and monitor log are in `schemamason-final-token-20261209/`.

Final recheck: restart requests for **all four** original pods returned HTTP400, `not enough free GPUs on the host machine`. All remain EXITED. No full-run release file was created and 0/960 scheduled cells ran. CPU admission audits continue locally. No automatic GPU restart is armed; maintained lifecycle guards remain enabled for stopped-pod cleanup/retention. Launch outcome: `schemamason-final-token-20261209/launch-outcome.json`.


## Revised lineup and deadline

User requires two Qwen and two Mistral models, excluding Nemo, with a hard stop by December 9 at 1 p.m. Central. Selected pinned Ministral-8B-Instruct-2410 as replacement; tokenizer/cache/mask validation and GPU smoke pending. Authoritative next-run configuration/results document: `schemamason-final-ministral-20261209/CONFIGURATION_AND_RESULTS.md`. No new pods or measured cells in this replacement cohort. Existing runtime/spend caps still apply.

Vista fallback check: user permits two Qwen models, ours-only, gh-dev, <=2h and 1pm deadline. SSH authentication prevented queue/image checks; no job submitted. Historical baseline timings cannot support matched GH speedup claims. Ministral CPU token-policy scalar and collection checks passed; GPU validation pending.


## December 9 — historical timeout token-policy repetitions

B-kb_859_Normalized is the single historical Mistral7 timeout (253 calls; 300-second generation deadline). Completed token-policy audit rejects this case and all eight original context exhaustions. Five fresh CPU admission repetitions started in `experiments/results/schemamason-timeout-token-repeats-20261209/`; not GPU timing results. GPU repeats blocked by request admission, whose bound estimates 300314764 holes for this task. No new pod provisioned. Guard dry-run resolves an EXITED pod without SSH. Gates 3/7; investigate conservative structural/prompt expansion before admitted GPU repetition.


## December 9 — 11:09 a.m. Central status checkpoint

Latest requested cohort supersedes preceding fallback notes: Qwen3-8B + Qwen3-4B, all four arms (SchemaMason, LLGuidance, XGrammar any_order with jump-forward, unconstrained), strict determinism enabled, 480 cells, 2 p.m. Central deadline. No submission/job ID or new measurements recorded; 0/480 completed. Last successful Vista queue check was ~10:54 a.m., with no user jobs. A fresh SSH status query at 11:08 a.m. has not returned, so live queue state is not verified. Authentication previously succeeded; remaining preparation includes integrating/auditing the Qwen3-4B pin, validating the latest four-arm Vista launcher, and GPU smoke before scaling. See root SCHEMAMASON_HANDOFF.md. Earlier four-pod run was confirmed stopped, 0/960 scheduled cells; this checkpoint does not constitute a new live RunPod query. No new speedup results from the requested Qwen cohort.


## December 9 — 11:15 a.m. Central: two Qwen pods allocated

Vista authentication failed; user explicitly authorized two RunPods. Secure RTX4090 and RTX PRO4500 requests failed capacity checks; no pods allocated by those attempts. Secure RTX A5000 pods now RUNNING: Qwen3-8B ib24kvgek9fkc1, Qwen3-4B bhi27qtzdu3i75, each $0.27/hour. Independent maintained launchd guards loaded at 60-second cadence, 7140-second session caps (~1:13 p.m. stop), interactive CREATE used. Setup in progress, 0/240 cells per model, smoke gates not yet passed. Neither pod stopped yet. Local raw paths: schemamason-qwen-final-20261209/raw/qwen8b and raw/qwen4b. Configuration/results: schemamason-qwen-final-20261209/CONFIGURATION_AND_RESULTS.md. Strict determinism mandatory across all four arms.

Monitor 2026-12-09T17:17:30Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, False, False), ('qwen4b', 0, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Deadline update 2026-12-09 11:24 Central: user requested continued execution and syncing. Both pods remain RUNNING. Maintained interactive DEADLINE confirmations applied for 2 p.m. Central, 1796846400; guards enabled. Full worker extension to 1:59 p.m. is queued at the post-smoke gate, with no setup/smoke repeat. No measured cells yet; syncing continues. Qwen8 CUDA kernel passed, Qwen4 toolchain build in progress. Neither pod stopped.

Monitor 2026-12-09T17:22:44Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, True, False), ('qwen4b', 0, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:24:39Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', None, False, True), ('qwen4b', 0, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

11:25 Central: Qwen4 bhi27qtzdu3i75 passed ALL smoke checks (including synthetic facts and strict determinism); full 240-cell run released with worker deadline 1:59 p.m., guard 2 p.m. Original Qwen8 ib24kvgek9fkc1 smoke import failed because deployment omitted benchmarking/grammar_headroom; 0 measured cells. Monitor stopped it (confirmed EXITED), restart failed capacity. Corrected source upload; no measurement retry. Monitor now stops only successful complete workers, retaining failed workers for repair until hard deadline. Replacement Qwen8 Secure A100-SXM4-80GB jnlebmmkco14e2 allocated $2.19/hour; bootstrap active. Combined active rate $2.46/hour within later $4–5/h approval. Raw logs of failed attempt retained; smoke gates now per model so Qwen4 is not blocked by replacement setup.

Monitor 2026-12-09T17:25:45Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', None, False, True), ('qwen4b', 2, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:26:18Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 0, False, True), ('qwen4b', 6, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:26:52Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 0, False, True), ('qwen4b', 7, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:27:26Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 0, False, False), ('qwen4b', 7, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:34:12Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 0, False, False), ('qwen4b', 10, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:34:46Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 0, False, False), ('qwen4b', 13, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:35:21Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 0, False, False), ('qwen4b', 13, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

11:36 Central: BOTH models passed all synthetic smoke checks including strict determinism and synthetic facts; full runs released independently. Qwen4 >=13/240 cells, Qwen8 replacement measured run starting. M-eval-088 SchemaMason Qwen4 compilation ~453s then context admission rejection (no generation); retain as rejection, not timeout or successful document. All live worker deadlines 1:59 p.m., guard deadlines 2 p.m. Continuous sync healthy, Mac idle sleep inhibited for monitor lifetime. Full completion before 2 p.m. remains uncertain; no stable latency or overall-validity claim yet. Gates remain 3/7.

Monitor 2026-12-09T17:36:29Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 2, False, False), ('qwen4b', 13, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:37:03Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 6, False, False), ('qwen4b', 13, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:37:37Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 7, False, False), ('qwen4b', 13, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:40:38Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 7, False, False), ('qwen4b', 16, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

## Guard deactivation authorized — 2026-12-09T17:42:15.795374+00:00

User explicitly answered: "Yes—disable both; I accept continued billing". Unloaded launchd services for current Qwen4 and replacement Qwen8, plus original failed Qwen8 guard. Verified no schemamason-qwen-final service remains loaded. Other unrelated pod guards remain untouched; default backup profile resolves a different historical pod name and refuses unrelated pods. AUTOMATIC_STOPS_DISABLED exists in this run folder. Monitor now syncs/reports only and will not stop pods on completion or at 2 p.m.; it does not exit at the old deadline. Billing can continue until manual stop or guards are restored. Monitor PID is in monitor.pid; Mac idle sleep inhibited for its lifetime.

IMPORTANT remaining limit: already-running Python workers retain their original 1796846340 (1:59 p.m.) internal administrative deadline. It cannot be changed merely by unloading launchd or editing the on-disk script. No active measured cell was interrupted or restarted. If still incomplete then, preserve reserved/unfinished cells and continue only unattempted cells in a separate segment; never repeat measured attempts. This continuation has NOT yet been implemented or armed. Per-cell 300-second generation limits and strict determinism are unchanged.

Monitor 2026-12-09T17:45:12Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 10, False, False), ('qwen4b', 16, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:45:46Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 13, False, False), ('qwen4b', 16, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:48:05Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 13, False, False), ('qwen4b', 17, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:48:39Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 13, False, False), ('qwen4b', 23, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:49:13Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 13, False, False), ('qwen4b', 26, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:51:28Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 14, False, False), ('qwen4b', 26, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:52:02Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 16, False, False), ('qwen4b', 26, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

Monitor 2026-12-09T17:55:59Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b_retry1', 16, False, False), ('qwen4b', 29, False, False)]. Detail: schemamason-qwen-final-20261209/live-status.json.

December 9 bottleneck check: verified synced completed-result hashes against GPU copies. Qwen4 completed-row preparation ~1687s versus generation ~152s; Qwen8 ~842s versus ~104s at this checkpoint. Several SchemaMason cells spent 338–472s preparing before conservative context-admission rejection without generation. Code prepares masks/completion artifacts before request-specific admission. User authorizes early abort for repetitive sequences/whitespace; distinguish heuristic early-stop from elapsed-time timeout, retain prefix/tokens/trigger and never claim repetition proves nontermination. No new live repetition detector has been installed; the current dominant delay is preparation, where no generation tokens exist to inspect.

## Live demo ready — 2026-12-09T18:00:11.614485+00:00

Dedicated pod y36f31k9g9ua4y, Secure RTX4090, $0.89/hour, pinned Qwen3-8B. Server ready at http://127.0.0.1:8788 through SSH tunnel; raw SSE requests/results under experiments/results/schemamason-live-demo-20261209/raw/. Primary unchanged flight run 20261209T175344Z-72de8eee: unconstrained schema-invalid, XGrammar any_order+jump-forward schema-invalid, SchemaMason valid and reference-matching. Baselines emitted forbidden flightId for rebook. All eight raw primary files SHA-256 verified locally; real stream events verified before final results. Separate UI repeat and custom boolean smoke retained; no retries merged into primary. Static tests 5 pass, JS syntax/format preservation checked, real browser tests passed incl mobile width and exports. Historical fallback evidence hash-verified and explicitly labeled.

Demo guards are OFF under user's continued-billing instruction, pod remains RUNNING for interactive use; no stop confirmed. Continuous sync PID recorded in demo sync.pid; tunnel PID in tunnel.pid. Do not duplicate servers. Source/usage root DEMO.md; compact results in demo RESULTS.md and flight-comparison.json. Easy access: ~/Desktop/SchemaMason Live Demo/. Existing two full-run pods and their monitor remain independent; original full workers still have the 1:59 p.m. application deadline despite billing guards being disabled. Do not claim the application deadline was removed. Gates remain 3/7.

Monitor 2026-12-09T18:11:43Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, False, True), ('qwen4b', 0, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:12:44Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, False, True), ('qwen4b', 0, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:13:18Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, False, False), ('qwen4b', 0, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

## Fresh GPU cohort — 2026-12-09T12:13:31-06:00

Two Secure A100-SXM4-80GB pods allocated via maintained interactive CREATE: Qwen8 rt6slyqmjwdsl3 and Qwen4 7y0m7my24649mc, $2.19/hour each ($4.38/hour experiment total; separate demo excluded). Both new workers launched setup with no administrative deadline. Automatic guards/stops remain disabled per explicit user authorization accepting continued billing. Per-cell 300-second generation cap remains unchanged. No scheduled cells yet. Per-model release requires all synthetic GPU smoke gates plus five-schema preparation pilot: identical token bounds/admission decisions and each preparation under 120s. This performance threshold gates experiment scaling only; it never changes compiler admission or truncates compilation. Sync/status monitor active, PID in monitor.pid. Local raw roots raw/qwen8b and raw/qwen4b; remote results /workspace/schemamason-preparation-fix/results.

## Presentation uptime authorized — 2026-12-09T18:14:25.555564+00:00

User explicitly requests keeping the live demo available through the December 9, 5 p.m. America/Chicago presentation. Keep demo pod y36f31k9g9ua4y and its model server running; do not stop at 2 p.m. or automatically at 5 p.m. No automatic billing guard is enabled. Sync remains active; monitor now reconnects a dead SSH tunnel without restarting inference. Mac idle sleep is inhibited for monitor lifetime; Mac must remain open and online. Latest health check: ready, pinned Qwen3-8B, strict determinism enabled. Stop only after presentation use is finished or user requests it. This instruction concerns the dedicated demo pod, not indefinite retention of completed full-experiment pods.

Monitor 2026-12-09T18:23:21Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 2, False, False), ('qwen4b', 0, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:23:55Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 5, False, False), ('qwen4b', 0, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:24:29Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 8, False, False), ('qwen4b', 0, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:25:03Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 13, False, False), ('qwen4b', 3, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:25:37Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 15, False, False), ('qwen4b', 6, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

2026-12-09T12:25:56-06:00: both fresh A100 models passed GPU smoke and five-case preparation pilot; full 480-cell rerun released. Slow cases now 22–32s on GPU hosts, all token bounds/admission outcomes exact. Initial13 Qwen8 matched cells retain identical status/output/prompt+output IDs. 64 regressions pass. Pilot and initial completed rows SHA256-verified locally. Status-only monitor running; guards and administrative deadlines disabled by explicit user authorization. See schemamason-preparation-fix-20261209/VALIDATION.md.

Monitor 2026-12-09T18:26:11Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 17, False, False), ('qwen4b', 9, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:26:44Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 23, False, False), ('qwen4b', 13, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:27:18Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 26, False, False), ('qwen4b', 16, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:27:52Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 27, False, False), ('qwen4b', 18, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:28:26Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 30, False, False), ('qwen4b', 23, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:29:00Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 32, False, False), ('qwen4b', 26, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:29:34Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 35, False, False), ('qwen4b', 27, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:30:08Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 38, False, False), ('qwen4b', 30, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:30:42Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 42, False, False), ('qwen4b', 32, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:31:16Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 45, False, False), ('qwen4b', 35, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:31:50Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 48, False, False), ('qwen4b', 38, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:32:24Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 49, False, True), ('qwen4b', 43, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:32:58Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 53, False, False), ('qwen4b', 45, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:33:32Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 58, False, False), ('qwen4b', 48, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:34:06Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 64, False, False), ('qwen4b', 50, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:34:40Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 68, False, False), ('qwen4b', 54, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:35:14Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 73, False, False), ('qwen4b', 58, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:35:48Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 77, False, False), ('qwen4b', 64, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:36:22Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 81, False, False), ('qwen4b', 69, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:36:57Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 84, False, False), ('qwen4b', 73, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:37:31Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 89, False, False), ('qwen4b', 77, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:38:05Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 92, False, False), ('qwen4b', 81, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:38:39Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 96, False, False), ('qwen4b', 86, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:39:14Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 100, False, False), ('qwen4b', 89, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:39:48Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 100, False, False), ('qwen4b', 92, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:40:22Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 100, False, False), ('qwen4b', 96, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:40:57Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 101, False, False), ('qwen4b', 100, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:42:06Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 101, False, False), ('qwen4b', 101, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:46:07Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 102, False, False), ('qwen4b', 101, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:47:16Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 103, False, False), ('qwen4b', 102, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:47:50Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 103, False, False), ('qwen4b', 103, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:51:15Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 104, False, False), ('qwen4b', 103, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:51:49Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 106, False, False), ('qwen4b', 103, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:52:24Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 106, False, False), ('qwen4b', 106, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:52:59Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 109, False, False), ('qwen4b', 106, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:53:33Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 111, False, False), ('qwen4b', 107, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:54:08Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 111, False, False), ('qwen4b', 109, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:54:42Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 111, False, False), ('qwen4b', 116, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:55:17Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 111, False, False), ('qwen4b', 119, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:55:51Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 111, False, False), ('qwen4b', 124, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:56:26Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 111, False, False), ('qwen4b', 128, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:57:35Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 111, False, False), ('qwen4b', 129, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:58:10Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 111, False, False), ('qwen4b', 135, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:58:44Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 116, False, False), ('qwen4b', 140, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:59:18Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 119, False, False), ('qwen4b', 142, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T18:59:53Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 123, False, False), ('qwen4b', 148, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:00:27Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 128, False, False), ('qwen4b', 154, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:01:37Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 129, False, False), ('qwen4b', 156, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:02:12Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 135, False, False), ('qwen4b', 160, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:02:46Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 140, False, False), ('qwen4b', 160, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:03:21Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 142, False, False), ('qwen4b', 163, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:03:55Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 148, False, False), ('qwen4b', 167, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:04:29Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 154, False, False), ('qwen4b', 167, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:05:38Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 156, False, False), ('qwen4b', 171, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:06:13Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 160, False, False), ('qwen4b', 171, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:07:22Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 163, False, False), ('qwen4b', 171, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:07:57Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 167, False, False), ('qwen4b', 171, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:09:41Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 173, False, False), ('qwen4b', 171, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:10:16Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 179, False, False), ('qwen4b', 171, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:10:51Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 181, False, False), ('qwen4b', 176, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:11:26Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 183, False, False), ('qwen4b', 180, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:12:01Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 185, False, False), ('qwen4b', 182, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:12:36Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 187, False, False), ('qwen4b', 183, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:13:11Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 190, False, False), ('qwen4b', 186, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:13:46Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 195, False, False), ('qwen4b', 187, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:14:21Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 197, False, False), ('qwen4b', 192, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:14:56Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 199, False, False), ('qwen4b', 196, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:15:31Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 201, False, False), ('qwen4b', 197, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:16:06Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 204, False, False), ('qwen4b', 200, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:16:41Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 205, False, False), ('qwen4b', 203, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:17:16Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 207, False, False), ('qwen4b', 205, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:17:51Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 208, False, False), ('qwen4b', 206, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:18:27Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 208, False, False), ('qwen4b', 207, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:19:02Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 208, False, False), ('qwen4b', 208, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:22:31Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 209, False, False), ('qwen4b', 208, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:23:41Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 210, False, False), ('qwen4b', 209, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:24:16Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 211, False, False), ('qwen4b', 210, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:24:51Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 212, False, False), ('qwen4b', 212, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:25:26Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 213, False, False), ('qwen4b', 213, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:26:01Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 215, False, False), ('qwen4b', 215, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:31:15Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 216, False, False), ('qwen4b', 216, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:31:51Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 217, False, False), ('qwen4b', 217, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:32:25Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 217, False, False), ('qwen4b', 218, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:33:00Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 218, False, False), ('qwen4b', 218, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:37:04Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 219, False, False), ('qwen4b', 221, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:37:39Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 219, False, False), ('qwen4b', 224, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:38:14Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 222, False, False), ('qwen4b', 224, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:38:49Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 224, False, False), ('qwen4b', 224, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:41:44Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 224, False, False), ('qwen4b', 226, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:42:20Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 225, False, False), ('qwen4b', 226, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:42:55Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 226, False, False), ('qwen4b', 226, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:47:01Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 226, False, False), ('qwen4b', 228, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:47:36Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 227, False, False), ('qwen4b', 229, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:48:12Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 228, False, False), ('qwen4b', 230, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:48:47Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 229, False, False), ('qwen4b', 231, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:49:22Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 230, False, False), ('qwen4b', 231, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:49:57Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 231, False, False), ('qwen4b', 231, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:51:07Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 231, False, False), ('qwen4b', 232, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:51:43Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 231, False, False), ('qwen4b', 233, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:52:18Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 232, False, False), ('qwen4b', 235, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:52:53Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 233, False, False), ('qwen4b', 236, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:53:28Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 235, False, False), ('qwen4b', 237, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:54:03Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 236, False, False), ('qwen4b', 238, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:54:44Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 237, False, False), ('qwen4b', 240, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:55:23Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 238, False, False), ('qwen4b', 240, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:56:06Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 240, False, False), ('qwen4b', 240, False, False)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

Monitor 2026-12-09T19:57:59Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', None, False, True), ('qwen4b', None, False, True)]. Detail: schemamason-preparation-fix-20261209/live-status.json.

## Final completion — 2026-12-09 13:58 Central

Both models completed 240/240 cells, worker exit 0. Raw results synced locally under experiments/results/schemamason-preparation-fix-20261209/raw/{qwen8b,qwen4b}. SHA256 checks passed: 1126 and 1094 files, zero mismatches. Both experiment pods confirmed EXITED: rt6slyqmjwdsl3 and 7y0m7my24649mc. Compute stopped; disks retained. Final secondary guard sync for Qwen4 differed only in SHA256.json timestamp (not measurement data); automatic deletion disabled for that stop. See completion-and-stop.json.

## Final analysis — December 9, 2026

480/480 cells complete and verified; both experiment pods EXITED. Reproducible local report: schemamason-preparation-fix-20261209/analysis/RESULTS.md; browser dashboard: schemamason-preparation-fix-20261209/analysis/index.html; slide-ready PNG/SVG and all-graphs.pdf; all 480 cell records in schemamason-preparation-fix-20261209/analysis/cells.csv. SchemaMason: 8/60 valid outputs, 7/60 joint schema+semantic passes, 1 unresolved semantic score per model; 45 context refusals and 7 AOT/compiler refusals per model. Matched schema-valid precompiled speedup vs XGrammar: 1.484x (8B), 1.431x (4B), n=8 each; compilation-inclusive 0.792x / 0.771x (slower). One measurement per cell, no stability claim. CPU masking on M-eval-140 is 7.1–7.3s of a 14.7s request. Broader gates remain 3/7.

Monitor 2026-12-09T20:23:24Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, False, True), ('qwen4b', 0, False, True)]. Detail: schemamason-per-hole-20261209/live-status.json.

Monitor 2026-12-09T20:23:57Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, False, False), ('qwen4b', 0, False, True)]. Detail: schemamason-per-hole-20261209/live-status.json.

Monitor 2026-12-09T20:24:31Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, False, False), ('qwen4b', 0, False, False)]. Detail: schemamason-per-hole-20261209/live-status.json.

## Per-hole rerun active — 2026-12-09

Explicit user-authorized targeted rerun. Existing Secure A100 pods restarted via maintained interactive START: qwen8b rt6slyqmjwdsl3 (154.54.102.53:12077), qwen4b 7y0m7my24649mc (154.54.102.47:18416), $2.19/h each. Both RUNNING, setup in progress; 0 measured cells. Guards and administrative deadlines remain disabled per user instruction; stop manually when work completes. New results root experiments/results/schemamason-per-hole-20261209; raw/<model> synced incrementally, pilot and full measured results remain separate from historical cohort. Local 65 regressions pass; Qwen8 sweep 60/60 yields 13 admissions (8 old +5 recovered), 40 context refusals, 7 preparation/AOT refusals. Qwen4 sweep in progress. Twelve initial adversarial checks passed (3 tasks x 2 selectors x 2 tokenizers); additional two recovered tasks under stress. GPU smoke plus three-task generation pilot required before release.

Monitor 2026-12-09T20:31:46Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 0, False, False), ('qwen4b', 1, False, False)]. Detail: schemamason-per-hole-20261209/live-status.json.

Monitor 2026-12-09T20:32:20Z: full release=False; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 3, False, False), ('qwen4b', 3, False, False)]. Detail: schemamason-per-hole-20261209/live-status.json.

Monitor 2026-12-09T20:33:28Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 3, False, False), ('qwen4b', 3, False, False)]. Detail: schemamason-per-hole-20261209/live-status.json.

Monitor 2026-12-09T20:34:02Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 3, False, False), ('qwen4b', 4, False, False)]. Detail: schemamason-per-hole-20261209/live-status.json.

Monitor 2026-12-09T20:34:35Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 9, False, False), ('qwen4b', 9, False, False)]. Detail: schemamason-per-hole-20261209/live-status.json.

Monitor 2026-12-09T20:35:11Z: full release=True; (model, cells, confirmed stopped, monitor error)=[('qwen8b', 11, False, False), ('qwen4b', 11, False, False)]. Detail: schemamason-per-hole-20261209/live-status.json.

## USER STOPPED — 2026-12-09 14:36 Central

User explicitly requested stopping work. Both experiment pods confirmed EXITED: rt6slyqmjwdsl3 (Qwen8) and 7y0m7my24649mc (Qwen4). Compute billing ended; disks retained. Both final guard syncs verified zero remaining differences. Final copies under experiments/results/schemamason-per-hole-20261209/raw/<model>/<pod>/__remote_paths/workspace/schemamason-per-hole/results/. Monitor stopped; local stress work stopped/finished. This rerun is INCOMPLETE: three GPU pilot tasks/model passed, but control M-eval-140 exposed LOCAL_TOKEN_BUDGET_MISMATCH and workers were halted. Do not claim this repair fully validated or merge the partial run into the completed 480-cell cohort. No further investigation, provisioning, or reruns authorized by the stop request. See USER_STOPPED.json.

## Demo presentation readiness — 2026-12-09T21:00:51.974085+00:00

Dedicated demo pod `y36f31k9g9ua4y`: RUNNING, Secure RTX 4090 at $0.89/hour. Website http://127.0.0.1:8788 verified ready, pinned Qwen3-8B, strict BF16 deterministic greedy decoding. Guard and automatic stop deadline remain disabled by explicit continued-billing authorization. **Stop status: not stopped, intentionally serving the presentation.** No new pod provisioned.

Five additional examples are installed: unsupported regex lookahead, one-token hole-budget refusal (32-token successful comparison), vessel inspection, race-record semantic error (recorded), and live invoice arithmetic semantic error. Primary live runs and exact outputs: `experiments/results/schemamason-live-demo-20261209/additional-examples-audit.json`. Raw GPU artifacts synced to this Mac under `experiments/results/schemamason-live-demo-20261209/raw/` and SHA-256 checked. Invoice expected 1919228289 cents; ours returned 6739100000 (schema valid, semantic fail). Corpus vessel/race tasks conservatively reject context admission in current live configuration; historical examples clearly labeled. No general correctness/admission-coverage claim.

Remote supervisor PID31688 (`scripts/keep_schemamason_demo_alive.sh`) recovered an intentionally ended idle server: replacement PID31964, fresh output `/workspace/schemamason-live-demo/results/server-20261209T205900Z-3584`, model load27.37s. It does not retry interrupted requests or provision GPUs. Live process IDs may change; inspect supervisor log. Mac sync monitor PID59466, tunnel recovery and caffeinate active. No 5PM stop cutoff. Keep Mac open/online. Stop supervisor/server only after presentation use or explicit user instruction, then use maintained pod stop tooling.

Instructions, expected facts, limitations, and demo order: root `DEMO.md`, also served at `/DEMO.md` via the website's Demo guide link. Core inference/compiler files were not updated in this demo deployment.

## Local repair completed — 2026-12-09 (after user requested retry)

No GPUs restarted; experiment pods remain at their last confirmed EXITED state
(14:36 Central). Fixed stale native deployment and tightened bounded-array
context accounting without changing prompts or schema alternatives. Final CPU
audit: Qwen3-8B and Qwen3-4B each admit 15/60 (previously 13); 38 context refusals
and 7 preparation/AOT refusals remain, zero unexpected errors, no lost admissions.
70 regression tests and 8 adversarial real-tokenizer runs pass; all 190 generated
holes meet their token caps and end in EOS. No new GPU latency/semantic claims.
Broader gates remain 3/7. Results and handoff:
`experiments/results/schemamason-local-admission-resume-20261209/RESULTS.md`.
Raw CPU certificates and adversarial traces are under `cpu-final/` and
`stress-final/` in that folder; hashes recorded in `SHA256SUMS`.

## Active rejected-cohort cold/warm rerun — 2026-12-09 15:25 Central

Pod rt6slyqmjwdsl3 restarted on the same A100-SXM4-80GB used previously; $2.19/h.
Qwen3-8B then Qwen3-4B, SchemaMason only, 52 prior refusals/model, separate cold/warm
requests, strict determinism. Target results by 16:10 Central. Guard enabled with
two-hour backstop. Current: package/bootstrap setup; 0 measured cells.
Configuration/results: experiments/results/schemamason-rejected-warm-cold-20261209/CONFIGURATION_AND_RESULTS.md.
Local raw destination: experiments/results/schemamason-rejected-warm-cold-20261209/raw.
Stop not yet confirmed for this new session; pod is RUNNING.
