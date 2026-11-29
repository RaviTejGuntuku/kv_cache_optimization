# CPU preparation audit and current six-case scope

This audit uses the eight unchanged schemas and original reference instances from
`experiments/specs/targeted_semantic60/tasks.json`. It is a reference-reachability
check, **not an LLM semantic-quality experiment or a baseline comparison**.

## Current scope after explicit user correction

Commit `236e2c273` deliberately rejects **M-eval-287 and T20** with
`UNSUPPORTED_COMBINATION`. The six retained cases are M-eval-293, M-eval-274,
M-eval-283, M-eval-253, M-eval-272 and M-eval-284. A production-policy regression
compiles/certifies all six and asserts rejection of the other two.

The rule is structural: branches must be independently constructible; consequences
cannot change or invalidate their already-chosen controller. Assertions proved
redundant are retained semantically and removed from the execution obligation. Positive presence groups cannot
be coupled to exclusions, dependencies, property counts or overlapping conditional
components. Unique item domains containing arrays are deferred. Scalar uniqueness,
closed scalar-record uniqueness, same-controller conditional trees and independent
positive presence groups remain supported. No task-ID, time or plan-size tests
implement this boundary. Forty-six focused tests pass after the controller-restatement refinement, with no skipped tests.

### Fresh corrected-scope verification

`corrected_scope/summary.json` records **6/6 full round-trip passes and 2/2 expected
policy rejections**, using Qwen3-8B's full 151936-slot vocabulary. M287 and T20 never
enter mask linking/export in this run. Every accepted reference is schema-valid
and exactly preserved both resident and after disk load.

| Task | Compile/certify s | Link s | Bundle MB | Disk load s | Outcome |
|---|---:|---:|---:|---:|---|
| M-eval-253 | 1.14 | 2.67 | 112.72 | 23.44 | Resident + disk pass |
| M-eval-272 | 1.03 | 2.33 | 94.15 | 18.56 | Resident + disk pass |
| M-eval-274 | 0.99 | 1.41 | 17.45 | 3.75 | Resident + disk pass |
| M-eval-283 | 0.91 | 0.99 | 7.74 | 1.43 | Resident + disk pass |
| M-eval-284 | 0.71 | 1.64 | 8.23 | 1.35 | Resident + disk pass |
| M-eval-287 | 0.01 | — | — | — | Expected policy rejection |
| M-eval-293 | 1.40 | 1.56 | 8.91 | 1.60 | Resident + disk pass |
| T20 | 0.14 | — | — | — | Expected policy rejection |

The six references exercise 62 holes and 256 tokens per execution mode. This is
scripted CPU reachability evidence, not model semantic accuracy.

Commit `12a090b65` permits repeated controller requirements when presence is
already established, identical source assertions, and scalar assertions entailed
by the already-enumerated finite root-guard alternatives. It does not invoke SAT.
A proof using only the enclosing root arm may still conservatively reject a
restatement requiring additional nested-guard facts. This implementation limit is
separate from the user's intended semantic rule.

A schema-position audit found **0/60** direct controller restatements in each of
`targeted_semantic60` and `feature_extraction60_candidate`, with no indirect
whole-guard/whole-arm references requiring resolution. This is a targeted audit,
not a full compiler-coverage sweep. After the refinement, all six freshly compiled
artifact hashes are **identical** to the artifacts used in the completed round-trip
cohort; `controller_refinement_artifact_identity.json` records the comparison.

The measurements below are **historical diagnostics from the frozen pre-correction
compiler**, retained intact. They do not override the current six-case support rule.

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

## Historical results: full 151936-slot Qwen vocabulary

**All eight compile, link and generate the exact original reference through strict
CPU masks. Seven also pass disk save/load and generation from the loaded artifact.**
T20 fails during artifact export, after successful resident generation. This does
not establish model-backed semantic quality, universal soundness, or eight working
disk artifacts.

Times below are seconds on this Mac. “Compile/certify” includes static
certification. “Link” includes mask preparation/certification. These are diagnostic
timings, not controlled baseline measurements.

| Task | Compile/certify | Link | Resident reference | Disk reference | Bundle MB | Load seconds |
|---|---:|---:|---|---|---:|---:|
| M-eval-253 | 0.96 | 1.98 | Pass | Pass | 120.66 | 23.06 |
| M-eval-272 | 0.91 | 1.97 | Pass | Pass | 101.11 | 18.72 |
| M-eval-274 | 0.80 | 1.19 | Pass | Pass | 17.80 | 3.27 |
| M-eval-283 | 0.72 | 0.86 | Pass | Pass | 8.05 | 1.32 |
| M-eval-284 | 0.75 | 1.20 | Pass | Pass | 8.55 | 1.82 |
| M-eval-287 | 1.45 | 2.10 | Pass | Pass | 11.61 | 2.09 |
| M-eval-293 | 0.97 | 1.43 | Pass | Pass | 9.25 | 1.48 |
| T20 | 8.24 | 45.19 | Pass | Export failed | — | — |

Resident checks cover **91 holes and 553 reference-steered tokens**, including EOS;
the seven disk checks cover 75 holes and 300 tokens. Every completed document
matches its original reference and validates against the original schema. Loaded
handles report zero compiler and mask-preparation time.

### T20 export failure and scope hold

The native mask server exited with **−9 (SIGKILL)** during `export_registry`.
`vmmap` captured a **13.9 GiB physical footprint** on this **8 GiB** host while
serializing the prepared registry. Serialization has substantial memory
amplification; the operating system's reason for SIGKILL was not independently
confirmed. An attempted protective SIGTERM happened after the process had already
exited; no signal was delivered. No schema-size rejection or compilation timeout
was introduced.

Evidence: `qwen_full/T20/result.json`, `native_memory_summary.txt`,
`memory_observation.jsonl`, and `resource_stop.json` under the raw directory.
Further T20-specific export work has stopped: the user explicitly deferred T20
(and M-eval-287). Their current policy rejection is an explicit scope decision,
not a classification inferred from this export failure.

### Tested storage checkpoint

Commit `8bfbc3699` introduces lossless run-length encoding of prepared completion
rows in native registry version 2. Version-1 dense registries still import; the
outer bundle format, checksums, exact restored tables and no-recompilation behavior
remain intact. Fourteen focused tests cover round trips, legacy import, malformed
lengths, overflow and prepared bundle execution.

A separate full-vocabulary M272 pilot in `rle_v2/` passes both resident and disk
checks. Its bundle shrinks from **101.11 MB to 94.15 MB**. This is a modest storage
improvement, **not a demonstrated fix for T20**. No T20 run was performed with that
change, and no speculative packed-edge or streaming transport was implemented.
