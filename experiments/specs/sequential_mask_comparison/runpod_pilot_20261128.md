# One-GPU Experiment 1 pilot — 2026-11-28

Authorized by the user: one RunPod GPU, measure the actual 12 tasks, estimate remaining duration before requesting additional GPUs. Completed pilot attempts are experiment results, not discarded warmups.

- Hardware: one NVIDIA A40 (48 GB), pod `22t3nslerec5n5`, quoted $0.59/hour plus storage.
- Safety: maintained lifecycle guard enabled; initial two-hour session limit. Reassess duration from measurements.
- Model: Qwen/Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`.
- Tasks: the unchanged 12 `initial` entries in `review_selection.json`.
- First wave: each task against ours/full hole mask (mode 2), XGrammar, llguidance, and unconstrained decoding; reasoning off, one seed, no retries. 48 attempts.
- Remaining matrix: ours modes 0/1 with reasoning off, then all six configurations with reasoning on. Total across both waves: 144 attempts.
- Same task generation wall-clock caps across systems: stress-12/stress-26 600 s; B-kb_451_Normalized 300 s; T06/T12/S10/control-19 180 s; T01/S06/S07/S11/control-04 120 s.
- Compilation/preparation is measured separately, without a task-cap admission rule. Generation deadline begins at first model call. End-to-end task time includes preparation.
- Generation has no aggregate answer-token cap. Ours mode 2 uses the existing certified per-hole completion allowances and declared generation profile; baseline generation ends on EOS, request deadline, or model context capacity. These differing completion policies must be disclosed in results.
- Record raw prompts/calls, generated tokens, preparation and generation time, schema validation, and distinct rejection/failure categories. Preserve failed attempts; resumption skips all reserved attempts.
- GPU raw artifacts remain remote until synchronized to the Mac. Derive timing summaries from synchronized artifacts.

The sum of first-wave generation caps is 188 minutes on one GPU, plus setup. This is a worst-case ceiling, not an estimated duration. The complete matrix's generation-cap sum is 564 minutes. Use pilot measurements to decide whether more GPUs are warranted.
