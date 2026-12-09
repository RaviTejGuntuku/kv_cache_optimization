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
