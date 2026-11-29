# Original rejection cases: CPU preparation and reuse readiness

This audit uses the eight unchanged schemas and original reference instances from
`experiments/specs/targeted_semantic60/tasks.json`. It is a reference-reachability
check, **not an LLM semantic-quality experiment or a baseline comparison**.

## Protocol

- Freeze the compiler, runtime, mask server, Python implementation modules and
  their SHA-256 identities before testing. Subsequent builds cannot change this run.
- Compile with the production numeric profile: 16 significant digits, decimal
  orders −12 through 12. Completion policy: value bytes 4096, array items 16,
  properties 16, key bytes 128, recursive calls 128, unrestricted JSON depth 3.
- Link real locally cached Qwen3-8B token bytes with mask mode 2. The deployment
  check includes all 151936 model vocabulary slots; unused slots are disabled.
- Steer the original reference through every runtime hole, checking each token
  and EOS against the actual native mask. No repairs or answer retries.
- Save the reusable bundle, close the resident handle, load from disk, and repeat
  reference steering in fresh runtime state. Validate the final document and exact
  reference equality independently.
- No compilation timeouts or schema rejection based on cost. No GPU or model
  weights are needed. Removed probability mass is not measured: a scripted CPU
  selector supplies no meaningful model probability distribution.

The first pilot uses M-eval-272. The initial `qwen` cohort covers the tokenizer's
151669 defined IDs. It is retained as diagnostic evidence, but its bundle dimension
is not the model's full 151936-wide output vocabulary. `qwen_full` is the deployment
compatibility check; these cohorts must not be silently conflated.

## Artifacts and current status

Runner: `experiments/analysis/optimization_support_readiness.py`.
Raw records: `experiments/results/pilot_20261129_optimization_preparation/`.
The snapshot identity, per-stage progress, saved bundles, resident/disk traces,
per-token allowed counts and exact results live there. A trace's `tokens` are
reference-steered tokens, not samples from a model. Timings include CPU instrumentation
and are readiness diagnostics, not a controlled performance comparison.

Audit is in progress; final per-schema results will be added after both cohorts
finish. Successful resident generation alone is not a completed disk-round-trip check.
