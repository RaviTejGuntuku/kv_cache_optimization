# Final Qwen-only SchemaMason timing validation on Vista

Authorized fallback December 9, 2026: Qwen3-8B and Qwen3-14B on gh-dev if feasible before 1 p.m. Central, with at most two hours of execution. Use the existing pinned image and model revisions; no container build/publish by the agent. Inspect current scheduler/account limits before choosing concurrent versus sequential execution. Do not assume two simultaneous gh-dev jobs are allowed.

Scope: SchemaMason only, 60 revised tasks per model, 120 scheduled cells. Explicit 4096-token hole caps including EOS; eight-token headroom; BF16, strict deterministic greedy seed 0, reasoning off, one attempt per cell. Preserve the deterministic v3 prompt bundle. Record both compilation-through-fulfillment and precompiled-generation timings, per-stage costs, exact token traces, admission refusals, schema and semantic results. Retain all interrupted/not-run cells at the deadline. No schema-specific tuning or retries.

Run a short representative pilot through the actual ARM64/container/native-mask path first. Validate correctness, prompt delivery, context admission and timing fields; estimate remaining runtime from observed results, including compilation. Admit the full remaining schedule only if the estimate fits with sync/save reserve. A two-hour completion estimate is currently unverified.

Saved baseline outputs and scores may be reused as historical controls only when task/schema/model revision/precision/prompts/decoding/scoring identities match. Determinism does not guarantee bit-identical outputs across CPU/GPU architectures or library stacks. Saved L40S/A40 baseline timings must not be used as matched denominators for new GH timing speedups. For fresh head-to-head latency claims, rerun corresponding baselines on the matched GH setup; this ours-only fallback makes no such claim.

Keep raw data on Vista until finalized, sync to the Mac, verify inventories/hashes, then analyze. Save one immutable result directory per run under experiments/results. The shared current configuration/results ledger remains experiments/results/schemamason-final-ministral-20261209/CONFIGURATION_AND_RESULTS.md.

## Current access check

December 9, approximately 10:48 a.m. Central: read-only SSH to ravitejg@vista.tacc.utexas.edu failed with publickey/keyboard-interactive authentication required. Queue availability, current partition/account limits, image presence and runtime feasibility were not verified. No allocation was requested and no job was submitted.
