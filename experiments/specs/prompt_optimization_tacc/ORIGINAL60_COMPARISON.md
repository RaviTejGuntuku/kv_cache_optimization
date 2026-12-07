# Original60 deterministic three-system comparison

User authorized 2026-12-01, after the three-task reproducibility pilot.
Estimate announced before submission:45–90minutes GPU time plus queue; request
one Vista gh-dev node for02:00:00. Earlier best-ours generation~12minutes and
historical XGrammar/plain~4.4/5minutes are lower-confidence sizing evidence;
strict math attention, compilation and difficult tasks need extra allowance.

Exactly the frozen targeted_semantic60/tasks.json, SHA256
a7b13ee6001b6cffeb7520c04e9996dcba77a065729a9fb1bf072c755bf0566a.
Qwen3-8B BF16 pinned revision, reasoning off, strict-same-stack-v1 runtime,
greedy decoding, fresh KV per document, retained KV between ours' holes.
60tasks×3systems=180evaluations, one generation per cell, no document retries.
Rotate system order deterministically across tasks. No separate cache repetitions.

- Ours:frozen typed seed, schema hidden, sequential semantic questions, mask2,
  same4096-byte value policy as strongest saved original60 result.
- XGrammar:any_order=False, one compilation thread, forced-token jump-forward.
- Unconstrained:whole-document schema-visible prompt, no token masks.

Compile each schema/system separately; record preparation separately from request
generation and validation. Keep per-token mask mass, full prompts, outputs, token
counts and memory measurements. Forced spans lack sampled logits and get no
fabricated mass measurement. Persist checkpoints and each result immediately.
Generation safety ceiling300seconds; session deadline reserves time to save.
No arbitrary compilation timeout. An interrupted/incomplete cell is not retried.

Use the same reference-facts scorer for all systems. Semantic scoring is separate
from schema conformance; a completed response in one Markdown JSON fence may be
semantically scored without changing its invalid JSON/schema outcome. Incomplete
outputs never count as semantic passes. Keep unknown/review separate from false.
Report schema-valid, semantic-pass, jointly-valid, rejection, incomplete and error.
Do not silently apply the prior ours-only manual review to this new cohort.

This diagnostic comparison does not claim AOT context certification for the typed
prompt backend; that remains an outstanding production gate. Record every failure.
GPU raw data must be synced and verified locally before analysis and graphs.

## Other-model extension, authorized December 5

Same tasks/templates/three systems, greedy and strict deterministic settings.
Three separate one-node gh-dev jobs,02:00:00 each, for Qwen3-14B,
Mistral-7B-Instruct-v0.3 and Mistral-Nemo-Instruct-2407. BF16 for all three;
Nemo differs from historical NF4 cohorts, so no isolated prompt-effect claim
across that precision change. Each model has its own raw directory and manifest.
Current qdevelopment allows1running/3submitted jobs; no multi-node workaround.
Observe first task group for infrastructure errors; do not silently substitute
sampling or disable deterministic algorithms. Completion within two hours is
not guaranteed, especially for larger models; keep partial records, no retries.

## Local deterministic renderer, ours-only — authorized December 6

One GH node, gh-dev, up to two hours; Qwen3-8B BF16, same pinned revision and
original60 manifest. Use deterministic_local_v1.json and the comparison runner
restricted to `ours`. One generation/task, no retries, greedy, reasoning off,
strict deterministic algorithms/math SDPA, mask2, max_value_bytes4096, existing
300-second generation observation ceiling. Context/history and response grammar
unchanged; typed AOT certificate remains unestablished. Keep new outputs separate.
Capture prompts, tokens, mask mass, timing, schema and semantic validation using
the same reference-facts scorer as the previous matched comparison. Do not rerun
baselines. First real tasks are the execution smoke check; preserve all outcomes.
Sync/inventory-verify raw artifacts locally before analysis. Compare semantics
against saved controls; timing across separate allocations is descriptive.
