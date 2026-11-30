# Prompt modes and stopping dataset-specific tuning

User direction, 2026-11-29: support selectable generic prompt interfaces; do not keep optimizing individual failures on the same60 development tasks. Task ambiguity and model limitations remain plausible explanations. Schema conformance stays invariant.

## Controls

- `--interface semantic_questions`: compiler questions, preserved multi-turn conversation.
- `--interface json_stream`: existing continuous JSON-prefix interface.
- `--interface questions`: legacy question interface.
- `--prompt-style upstream|extraction_complete`: existing JSON-stream variants; extraction_complete is not silently applied to other interfaces.
- `--schema-context include|omit`: context visibility for semantic questions and JSON prefix. Include preserves existing full-schema behavior. Omit withholds the separate schema and removes structurally matching full-schema JSON blocks embedded in upstream task/source text. Semantic questions render local constraints, branch predicates, and acknowledgments deterministically in English rather than serializing raw JSON Schema. Actual answer data may still be JSON. Original source facts and field names remain. The compiler and masks still receive the full original schema.
- `--decoding sampled|greedy`: sampled preserves the previous temperature0.6/top_p0.95/top_k20/seed0 policy; greedy uses masked argmax with do_sample=false. Modes/settings must be recorded in results; do not set temperature0 on the sampled division path.

Defaults preserve existing behavior. No previous GPU results are relabeled as greedy or schema-hidden. These controls do not establish that a mode improves accuracy.

## What schema omission is not

It does not rename fields, erase source facts because they contradict a reference, alter constraints, disable masks, repair output, or retry. Embedded-schema removal records its exact locations and hashes for inspection. Hiding schema-like JSON from a task whose actual subject is that schema may change the task; inspect the transformed context rather than assume omission is appropriate for every workload.

Conflicting response-format instructions are a separate factor. Existing semantic protocol says the runtime assembles the final document and the model answers only the current question. The upstream prose can still contain whole-document instructions. No controlled GPU experiment has established the effect of deleting those instructions. Do not heuristically remove mixed sentences that also specify facts or inclusion policy.

## Evaluation discipline

The original60 tasks are development-exposed. Freeze a small set of general modes and a source-grounded scoring policy before further comparisons. Use separate unseen tasks to decide whether an interface generalizes; do not repeatedly adjust prompts after inspecting held-out errors. Keep all regressions and task-quality disputes visible. Baseline success is evidence, not an oracle; shared failures are not proof of irreducible model incapacity.

Prefer a clean greedy-versus-sampled or schema-included-versus-hidden comparison to further per-case prompt patches. Keep the other dimensions fixed. Later architecture comparisons need matched decoding settings; old sampled baselines cannot prove a pure architecture advantage over a new greedy system.

## The36K context case

B-kb_899_Normalized used99 model calls. Its completed run reached29,453 input tokens. A CPU replay of the full-description repair reached36,047: this was accumulated initial context plus questions, answers and acknowledgments, **not36K generated tokens**. That repair was never GPU-deployed. Concise recovered descriptions reduced the replay to30,962 input tokens, still a large conversation. Hiding the full schema is a separate mode worth measuring, not proof that the accumulated-hole overhead is solved.

## Frozen factorial pilot

[Matrix](../../experiments/specs/prompt_modes/20261129_matrix.json):12 original60 development tasks,8 configurations,96 documents. Both GPUs exercise both interfaces. Qwen3-8B, reasoning off, mask2 with per-token removed mass, fresh document KV and retained within-document KV, seed0, no retries. Five-minute generation deadline per document; approved one-hour hardware session also includes setup. Incomplete cells remain reported. No winner is inferred from unequal task subsets. CPU checks establish integration, not a proof of global correctness.

Scoring is frozen before outcomes. Known exact-output reviews apply symmetrically; new ambiguous outputs stay flagged for source review, with automatic scores preserved. This pilot cannot establish cross-model generalization.

After all96 cells finish, use remaining authorized GPU time to evaluate the selected mode on the other48 original60 tasks. Select lexicographically by schema-valid completion count, reviewed semantic pass count, and aggregate generation time. This rule is frozen before any GPU outcome. Any unresolved semantic adjudication makes selection provisional. Reuse the12 screening outputs; do not regenerate them. Report incomplete confirmation cells, and do not call the12-task screen a full60 result.
