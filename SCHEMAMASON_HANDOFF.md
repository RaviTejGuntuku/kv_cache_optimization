# SchemaMason handoff — December 9, 2026

## Start here: latest user request supersedes older plans

The immediate experiment is **Qwen/Qwen3-8B and Qwen/Qwen3-4B**, each on the same hardware across four arms: SchemaMason, LLGuidance, XGrammar **any_order=True and jump-forward enabled**, and unconstrained decoding. Use revised60: 60 tasks × 2 models × 4 arms = **480 scheduled cells**. The latest delivery deadline is **December 9, 2026, 2 p.m. America/Chicago (20:00 UTC)**, superseding 1 p.m. and the earlier four-model/960-cell launch. Do not accidentally execute the older Qwen14/Nemo/Ministral configuration as the latest request.

**Strict determinism MUST be on:** BF16, greedy decoding, seed 0, reasoning disabled, deterministic PyTorch algorithms, math SDPA, TF32 off. Fail on unsupported deterministic operations; never silently turn determinism off. One attempt per scheduled cell, no output repair or hidden retries. Preserve all refusals/failures/unfinished cells.

The user wants measured speedups. Fresh matched hardware/software baseline timings are needed; old RunPod baseline timing is not a valid denominator for GH timing. Deterministic decoding does not guarantee identical outputs across architectures/software. Saved baseline semantic scores can be historical controls if configuration/rubric matches. Measuring optimization gains against old SchemaMason additionally requires a matched old-code control; four-arm timings alone establish baseline comparisons, not that causal improvement.

Report both end-to-end boundaries: compilation/preparation through fulfillment, and generation with a precompiled artifact and empty document KV. Record mean/median per task when repetitions exist, stage bottlenecks, token work, correctness and semantic failures. One sample per cell is not a stable repeated-measure estimate. Previous five/ten-repeat studies are separate cohorts.

## Live run update — December 9, 11:18 a.m. Central

Two Secure RunPod RTX A5000 pods are now running setup: Qwen3-8B `ib24kvgek9fkc1`, Qwen3-4B `bhi27qtzdu3i75`, $0.27/hour each. This supersedes the older no-submission status below. Vista authentication failed again. Maintained independent 60-second guards enforce 7140-second session caps (~1:13 p.m. Central); do not extend them. Qwen4 pin is integrated and actual tokenizer/profile fingerprint check passed. Both workers launched; GPU smoke and full 480 measurements pending. Controller `scripts/monitor_schemamason_qwen_final.py` runs locally, PID recorded in the run folder; checks both smoke gates before release, syncs raw artifacts, verifies final hashes, and uses the maintained guard to stop each completed pod. Independent guards remain active if controller fails. Follow `experiments/results/schemamason-qwen-final-20261209/{CONFIGURATION_AND_RESULTS.md,pods.json,live-status.json,monitor.log}` and shared `schemamason-runpod-status.md`. Never start duplicate workers or controllers. Source bundle SHA recorded in `bundle.sha256`; exact deployed archive remains `/tmp/schemamason-final-token-bundle/bundle.tar.gz`.

## Earlier state / preparation notes (superseded where noted)

- Branch: `codex/static-context-short-prompts`; origin: `https://github.com/RaviTejGuntuku/kv_cache_optimization.git`. Work is on this branch, not merged into main. Fetch/check remote before continuing; avoid force-push or rewriting history.
- User authenticated Vista through an SSH control connection. Last successful check: `ssh -S /tmp/schemamason-vista-auth/control ravitejg@vista.tacc.utexas.edu ...`. The socket is ephemeral, not a credential archive. If expired, the user must authenticate in their own Terminal; never request passwords in chat.
- Vista check at ~10:54 a.m. Central: no user jobs in squeue; gh-dev up, 15 nodes allocated, 4 completing, 1 reserved. These are historical observations, **recheck live**. Pinned image and toolchain READY existed. No new Vista allocation/job has been submitted in this conversation.
- Account association includes `ccr26042`. Current qdevelopment limits were NOT verified: a sacctmgr query used an unsupported field. Earlier notes say one running/three submitted jobs, so do not assume two concurrent jobs or use multi-node requests to bypass limits.
- Read user AGENTS.md: agents may submit authorized Vista jobs, after stating node count/partition/runtime and reporting job ID. This explicit user rule supersedes stale skill text saying the user must submit every job. User already authorized the Vista fallback and final comparison; no redundant approval question is needed.
- Check queue/QOS limits, cached models, exact container runtime dependencies and available time. Prepare the latest two-model/four-arm spec and launcher; the existing Vista launcher has OLD defaults and is not ready unchanged. Pilot actual ARM64/GPU path before scaling; estimate runtime including compilation and reserve time for save/sync. Cannot currently promise completion by 2 p.m.
- `Qwen/Qwen3-8B` pin: `b968826d9c46dd6066d109eabc6255188de91218`. API-resolved **Qwen/Qwen3-4B** candidate pin: `1cfa9a7208912126459214e8b04321603b3df60c`. The 4B pin has NOT yet been integrated into the catalog, tokenizer profile audited, or GPU-smoked. Do not substitute Qwen3-4B-Instruct-2507: that was a discarded earlier proposal.
- Before deployment, commit/freeze the actual files and record hashes. Earlier bundles included uncommitted files, so commit ID alone was not their source identity.

## Code map and implementation contract

Read `docs/optimization/GOAL.md`, `STATUS.md`, `ROOT_CAUSE.md`, `SUPPORT.md`, and `TOKEN_COMPLETION_CONTRACT.md`. Broader project gates remain **3/7**, not universally verified.

- `implementation/prepared_schema.py`: reusable prepare/save/load/generate API. Explicit `max_hole_tokens=T` selects token policy; calls without it retain historical byte-policy behavior. Token-policy generation requires preserved semantic context admission.
- `implementation/token_completion.py`: tokenizer-linked policy, per-hole AOT sufficient completion checks, EOS included. Internal wire envelope derives from `(T-1)*max_decoded_token_bytes`; bytes are not the user resource contract. Local constructor oracle is conservative, not an exact shortest-token search. Some complex distinct-array fieldwise paths explicitly refuse admission.
- `context_plan.py`, `preserved_context_admission.py`, `context_admission.py`: all-path context admission. Sequential costs sum, exclusive alternatives take max, repeats use bounded multiplicity. Required invariant: accumulated prompt/history/framing + reserved answer tokens **< context limit − headroom**. Fully static plans pre-tokenize whole framed chunks; dynamic plans still use conservative profile bounds. Every allowed token must preserve a bounded valid continuation; finite context alone does not ensure valid termination.
- `aot_masks.py`, `runtime/mask_server.cpp`, `runtime/stream_frontier.hpp`, `runtime/main.cpp`, `semantic_question_generation.py`: sealed domains, token-aware masks, token event identity, EOS reservation and budget enforcement.
- Prompt sequence is preserved by performance-only changes. Changing byte budget to explicit token budget is a NEW configuration that can change permitted outputs near boundaries. Do not claim automatic semantic equivalence.
- Performance work: precomputed scalar completion tables; context envelopes/hash prefixes moved out of request runtime; local vocabulary serialization prepared once; native local masking/transport work. Link measured studies below rather than claiming global speedups.
- Backend progress is an assumption. Hardware failure or external wall-clock cancellation is an interruption, not proof that the token completion contract holds. Do not reclassify admitted dead ends/context exhaustion as acceptable AOT refusals.

## Current correctness blockers

- Completed Mistral7 token-policy CPU audit: **4 admitted / 60, 49 context rejections, 7 preparation rejections**. This is admission coverage, not original benchmark accuracy. Other model audits may be partial; inspect files, do not assume they are running or complete.
- Historical timeout `B-kb_859_Normalized`: current bound estimates **300,314,764 holes**, with enormous conservative context bound. It rejects before execution, as do the eight historical context-exhaustion configurations. This is not proof of unsatisfiability. Investigate structural/prompt expansion before claiming adequate coverage or GPU termination evidence for these cases.
- Evidence: `experiments/results/schemamason-final-token-20261209/preflight-mistral7b/`, `experiments/results/schemamason-timeout-token-repeats-20261209/`. CPU admission repetitions are NOT GPU performance measurements.
- Tests: token-policy checkpoint 117 regression tests passed; Ministral addition 22 context regressions passed and two actual-tokenizer adversaries terminated validly with strict boundary rejection. Latest runner/scorer checkpoint: 44 tests passed. These are finite evidence, not formal verification.

## Experiment runners / settings

`implementation/prompt_optimization_tacc.py --stage compare` → `original60_deterministic_comparison.py` → `targeted60_experiment.prepare` and `resident_experiment.evaluate`. Current CLI supports `--systems ours xgrammar_any_order llguidance unconstrained`, `--strict-determinism --seed 0 --repetitions 1 --weight-precision bf16 --schema-context omit --semantic-scoring revised60-facts-v1 --max-hole-tokens 4096 --context-headroom-tokens 8`. Use deterministic_local_v3 bundle and `experiments/specs/revised_semantic60/{tasks,split}.json`. Baselines still see full schema. Source references must never enter generation prompts.

`implementation/gpu/smoke_schemamason.py`: separate synthetic four-arm smoke validates token policy, baseline prompt equality, schema validity, forced spans, trace coverage, timing windows, pinned libraries and determinism. Synthetic factual accuracy is retained but not an operational gate. The earlier Mistral smoke had factual check FALSE; do not hide it.

Pinned prior GPU stack: torch 2.9.0+cu128, transformers 4.57.1, xgrammar 0.2.8, llguidance 1.9.1. Verify Vista actual stack, do not assume it matches. Vista image: `/scratch/11504/ravitejg/containers/kv-cache-research_vista-cu128.sif`, expected SHA256 `c923c4d510b04a4426f4f59b39862cbf2e10e9858c135547d3ba653c3d62f444`. Toolchain `/scratch/11504/ravitejg/headroom-toolchain/READY`; repo `/scratch/11504/ravitejg/kv_cache_research`; raw runs `$SCRATCH/headroom_results`. `scripts/execute_prompt_optimization_vista.sh` has useful image/native-build/runtime checks but old task/model/arm defaults: update deliberately, don't run as-is.

## Results and provenance — do not merge cohorts

1. Original 960-cell run: `experiments/results/schemamason-20261208/analysis/results.md`. SchemaMason schema-valid Qwen8 59/60, Qwen14 59/60, Mistral7 50/60, Nemo 59/60 = 227/240; adjudicated joint 147/240. XGrammar schema 211/240, joint 143/240; unconstrained schema 222/240, joint 179/240. Historical settings/rubrics apply. User reviewed nine ambiguous cases as passes; preserve both automatic and adjudicated verdicts and the original scope. Do not propagate blanket passes to new outputs without matching source/rubric evidence.
2. Performance pilot: `experiments/results/schemamason-performance-20261208/analysis/`.
3. Matched later runtime study: `experiments/results/schemamason-final-validation-20261209/analysis/REPORT.md`. 160 valid timing requests / 80 exact paired output+prompt/token/mask matches. Task-balanced precompiled mean 7.2406→5.6504 sec (22% lower); compile-inclusive 14.4295→15.1206 sec (4.8% higher). Five repeats, extended to ten on noisy tasks; strict full-run stability gate FALSE (M052 cold-control CV 10.139%). Not proof of global superiority. No new semantic rubric scoring in that study. Separate v4 coverage GPU check 36/36 valid across 18 admitted Nemo tasks.
4. Termination evidence: `schemamason-termination-audit-20261209/REPORT.md`, `schemamason-full-hole-stress-20261209/`. Historical 448 admitted adversarial executions valid; byte-policy cohort. Later token-policy evidence is in `schemamason-token-policy-20261209/`.
5. Failed final four-pod launch: `schemamason-final-token-20261209/`: **0/960 scheduled cells**, not zero accuracy. Nemo setup failed `dune clean` with `rmdir(_build): Directory not empty` on mounted storage. Unnecessary cleanup removed in commit `498ac3393`; deployment excludes Mac build caches. All four pods were stopped before full release. Restart failed for insufficient free host GPUs. Source hashes, logs, smoke and stop records retained.
6. Superseded replacement configuration: `schemamason-final-ministral-20261209/CONFIGURATION_AND_RESULTS.md`. Selected Ministral-8B-Instruct-2410 pin `2f494a194c5b980dfb9772cb92d26cbb671fce5a`, byte-BPE/framing audited and registered, CPU smoke passed; no replacement GPU benchmark. Pinned config limit is 32768, NOT the advertised 128k. This remains useful future work but is not the latest two-Qwen request.

## Resource safety and last observed state

RunPod guard: `scripts/runpod_idle_guard.sh`, profiles under `/Users/tejguntuku/.runpod_idle_guard/`. Never commit credential/env/state directories. Use maintained interactive CREATE/START confirmations; keep guard on. Live price/availability and duplicate-run checks required. Previous approval up to four GPUs, three hours each, $15.60 compute plus storage; new deadline is NOT increased spending approval. Current choice is Vista; don't automatically spend on new RunPod instances.

Failed run IDs: Qwen8 `g062ryeblzvrhh` (L40), Qwen14 `u28tr7do00zr0b` (L40S), Mistral7 `3hqxf2erwpgr2z` (L40S), Nemo `kl5i5de4wo8n2i` (A40). All were confirmed EXITED. Latest API list later contained only the stopped Qwen14 pod among these; others no longer listed, likely guard cleanup. Recheck live. Qwen14 final sync changed during shutdown, so its disk was retained for recovery. Do not claim all its final artifacts SHA-verified.

`experiments/analysis/schemamason_final_monitor.py` is tied to the OLD four-pod run and paths. It automatically stops peers if one pre-full worker fails; this released scarce capacity in the failed launch. Do not reuse blindly for the new two-Qwen run. No live monitor or GPU job should be assumed from old logs.

## GitHub versus local data / easy access

Relevant runner/scorer/task files formerly local-only are checkpointed in `112c81767`. The handoff commit and branch push are being verified with this document. A push of this branch is not a merge into main.

Large raw GPU artifacts, copied build trees, website assets, and unrelated historical workspace files are NOT all committed. Local raw path for failed run: `experiments/results/schemamason-final-token-20261209/raw/<model>/<pod>/__remote_paths/workspace/schemamason-final-token/results/`. Original and later raw cohorts have their own `raw/` directories. Tracked reports are not substitutes for raw data; a GitHub-only successor needs a separate raw-data transfer from this Mac/retained remote storage before reanalysis. Check `git status` for unpublished files; do not bulk-add the workspace or claim everything is backed up.

Desktop folders: `~/Desktop/SchemaMason Results - 2026-12-08/` (historical reports, GPU Runtime Validation, Token Budget Correctness, Final Token-Policy GPU Launch), `~/Desktop/SchemaMason Final Experiment - Dec 9/`. Local report site historically at `http://127.0.0.1:8771/schemamason-report/`; verify server state. Shared durable ledger: `experiments/results/schemamason-runpod-status.md`. Most important latest-request override is this document.

Remaining unrelated/unpublished edits include short-context pilot README/runner/tests, best-prompt-review webpage, research documents and historical artifacts. Preserve them. Do not assume their provenance or stage them just to make the tree clean.
