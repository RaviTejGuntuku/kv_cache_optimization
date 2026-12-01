# Restored sequential prompt and reproducibility check

Authorized by the user on 2026-12-01: restore the strongest original60 interface,
ensure runtime determinism, and request one Vista gh-dev node for two hours.

Use the frozen typed_seed_template.json, omit schema syntax, retain source and
sequential answers/KV, reasoning off, greedy selection, mask2, no document retries.
Do not modify the schema compiler's support rules or masks. The prompt backend is
the changing compiler/runtime interface. No new prompt optimization is requested.

Strict mode sets CUBLAS_WORKSPACE_CONFIG before CUDA initialization, deterministic
PyTorch algorithms (errors, not warnings), math SDPA only, no TF32, no reduced
precision BF16/FP16 reductions, fixed threads and seed. Record effective settings,
model/tokenizer revisions, packages and GPU. This is a reproducibility mode, not
timing-comparable to earlier optimized-kernel measurements. Cross-device or
cross-version bitwise identity is not promised.

Pilot: M-eval-179, M-eval-052 and M-eval-364, three independent fresh-document
executions each, same model and immutable templates. Compare exact input/output
token sequences, masks and final JSON, excluding timings. A mismatch fails the
reproducibility check; no majority voting or selecting a passing repetition.
Qwen3-8B BF16 initially. Save each repetition and mask-mass measurements.
Broaden to original60 only after the pilot passes and allocation time permits.

Important unresolved gate: current AOT context admission covers short prompts,
not this typed sequential template. The restoration must not be advertised as
certified AOT admission until its own bound is implemented and tested. Diagnostic
pilot execution is distinct from that production completion claim. Retain the
existing per-hole masks and expose every incomplete or refused result.

GPU data is synced to the Mac before accuracy or performance analysis. The
two-hour allocation includes setup and saving; completion of all60 is not promised.
