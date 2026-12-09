# Final two-Qwen comparison — December 9, 2026

## Authorized configuration

Qwen/Qwen3-8B at b968826d9c46dd6066d109eabc6255188de91218 and Qwen/Qwen3-4B at 1cfa9a7208912126459214e8b04321603b3df60c. Revised60, four arms: SchemaMason, XGrammar any_order=True with jump-forward, LLGuidance, unconstrained. 480 cells, one attempt each. Strict deterministic algorithms, BF16, greedy seed 0, reasoning disabled, TF32 off, math SDPA. Hole cap 4096 tokens including EOS, context headroom 8; unchanged v3 prompt bundle. Record compilation-to-fulfillment and precompiled generation separately; retain failures/refusals/unfinished cells. No performance-stability claim from single measurements.

## Resource limits and smoke gate

Two independent Secure RTX A5000 24GB pods, listed $0.27/hour each, initial 7140-second limit extended by user instruction to 2 p.m. Central. Independent maintained lifecycle guards loaded at 60-second cadence before interactive CREATE. Stop sooner on completion. Vista authentication failed again; Secure 4090 and RTX PRO 4500 creation returned capacity-unavailable without allocating pods.

Run synthetic four-arm GPU smoke on each pod before releasing full runs. Both models must pass strict determinism, schema, trace, timing, and forced-path checks. Full 480-cell completion within available time is unverified. Qwen4 actual tokenizer/backend and chat-template fingerprints exactly match existing audited Qwen EncodingProfile; no profile relaxation.

## Status

Qwen8 pod ib24kvgek9fkc1 created 11:13 Central; bootstrapping. Qwen4 pod bhi27qtzdu3i75 created 11:13 Central; bootstrapping. No scheduled measurements yet. Raw sync roots: raw/qwen8b and raw/qwen4b under this folder. Remote results on each pod: /workspace/schemamason-final-token/results. Both guards now stop at 2 p.m. Central; exact deadlines retained in private guard state and public pod manifest when resolved. No stop confirmed yet.

## Analysis integrity

Only analyze after syncing raw results to this Mac and verifying hashes. Compare methods within model/hardware. Historical timings remain separate; this run alone does not identify causal gains against an old SchemaMason version. Automatic and user-adjudicated semantic scores remain distinct. No blanket pass propagation from historical ambiguous cases.

## 11:24 a.m. deadline update

User requested no premature stop and continuous syncing. Both maintained interactive DEADLINE confirmations applied: 1796846400 (2 p.m. Central). Planned worker deadline 1796846340 (1:59 p.m.; one minute save reserve). Monitor replaces only the idle post-smoke supervisor, preserving setup and smoke artifacts and refusing if measured cells already exist; no model/prompt/decoding changes or repeated measured cells. Raw worker-extension.json records the transition. Sync approximately every 30 seconds plus transfer time. Two pods from 11:13 to 2 p.m. cost at most about $1.50 compute plus storage. Full completion remains unverified until throughput is measured.

## 11:28 a.m. recovery / active execution

Qwen4 pod bhi27qtzdu3i75 passed every smoke gate including synthetic facts; full 240-cell schedule running, first seven rows synced. Worker extension verified at 1796846340, without repeating smoke. Qwen8 original pod ib24kvgek9fkc1 stopped after a missing-module smoke import failure (benchmarking/grammar_headroom omitted from upload). No model measurement was attempted there. Restart and replacement A5000 provisioning failed capacity. Failed attempt artifacts remain under raw/qwen8b.

Qwen8 replacement jnlebmmkco14e2 is Secure A100-SXM4-80GB at $2.19/hour. Bootstrapped; corrected worker launched. Raw artifacts now use raw/qwen8b_retry1. Active combined price $2.46/hour; expected total compute through 2 p.m. remains below $7, plus storage, including the stopped attempt. Both hard guard deadlines confirmed 2 p.m. Interactive CREATE and DEADLINE used. Different GPU architectures across models: compare arms within model, not cross-model absolute latency.

Smoke gates are now independent per model: a passing model proceeds immediately. Monitor stops only a successful complete worker; failed workers remain available for repair under the hard deadline. The previous behavior stopped a repairable Qwen8 setup failure too early; it has been corrected. Partial results sync about every 30 seconds plus transfer time. Full completion ETA is not established yet.

11:36 Central: BOTH models passed all synthetic smoke checks including strict determinism and synthetic facts; full runs released independently. Qwen4 >=13/240 cells, Qwen8 replacement measured run starting. M-eval-088 SchemaMason Qwen4 compilation ~453s then context admission rejection (no generation); retain as rejection, not timeout or successful document. All live worker deadlines 1:59 p.m., guard deadlines 2 p.m. Continuous sync healthy, Mac idle sleep inhibited for monitor lifetime. Full completion before 2 p.m. remains uncertain; no stable latency or overall-validity claim yet. Gates remain 3/7.

## Guard deactivation authorized — 2026-12-09T17:42:15.795374+00:00

User explicitly answered: "Yes—disable both; I accept continued billing". Unloaded launchd services for current Qwen4 and replacement Qwen8, plus original failed Qwen8 guard. Verified no schemamason-qwen-final service remains loaded. Other unrelated pod guards remain untouched; default backup profile resolves a different historical pod name and refuses unrelated pods. AUTOMATIC_STOPS_DISABLED exists in this run folder. Monitor now syncs/reports only and will not stop pods on completion or at 2 p.m.; it does not exit at the old deadline. Billing can continue until manual stop or guards are restored. Monitor PID is in monitor.pid; Mac idle sleep inhibited for its lifetime.

IMPORTANT remaining limit: already-running Python workers retain their original 1796846340 (1:59 p.m.) internal administrative deadline. It cannot be changed merely by unloading launchd or editing the on-disk script. No active measured cell was interrupted or restarted. If still incomplete then, preserve reserved/unfinished cells and continue only unattempted cells in a separate segment; never repeat measured attempts. This continuation has NOT yet been implemented or armed. Per-cell 300-second generation limits and strict determinism are unchanged.
