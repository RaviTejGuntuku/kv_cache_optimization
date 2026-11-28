# Implementation status and remaining roadmap — 2026-11-26

**Latest runtime/performance checkpoint:** [caches, measured GPU comparison, and remaining work](implementation_checkpoint_20261126_caches.md).

**Earlier coverage checkpoint:** [29/44 compiler acceptance, completed changes and remaining blockers](implementation_progress_20261126_compatibility.md). Counts below preserve the earlier planning snapshot.

This is the current planning checkpoint. Older milestone counts in implementation_roadmap.md are historical, not current readiness claims.

## Where we are

The engine exists and runs end to end. The selected compiler contract is not completely implemented, production serving integration is unfinished, and full paper evaluation has not run. Compiler acceptance does not establish model completion. The original study's accepted-but-incomplete cases remain a primary evaluation target, including simple schemas.

Measured evidence:

- Original headroom44: 22 compiled, 22 rejected; 6/24 stress and 16/20 controls accepted. Of 29 schemas with historical constrained-decoder failures, nine currently compile.
- Separate 30-task GPU development set: our system completed 25/25 generation cases and returned five expected compiler errors. This is not original-headroom44 completion evidence.
- Original PII schema: valid alternatives reachable; two invalid documents permitted through EOS by both XGrammar mask modes; strict llguidance rejects construction. This is CPU enforcement evidence, not model-output frequency.
- 427 Python regressions passed after the identifier change; 16 focused tests and OCaml tests passed after the subsequent closed-key disjointness change.

## Why the remaining22 reject

Classification is based on the first observed blocker, checked against compiler_support_policy.md. It is not proof that the rest of a schema fits the policy. Counts must not be treated as projected acceptance gains.

| First blocker | Count | Original suite IDs | Classification / action |
|---|---:|---|---|
| Mixed/open pattern dictionaries and open records | 4 | stress26,27,33; control10 | Missing object constructors. Implement named/pattern/additional-key handling within disjointness policy. |
| Applicator plus sibling constraints | 4 | stress12,39,44; control09 | Missing exact intersections. Analyze each complete combination; retain rejection if it actually couples excluded choices. |
| Conditional consequences beyond required fields | 1 | stress20 | Missing conditional constructor. Support consequences within the isolated-controller contract; do not add arbitrary conditional composition. |
| Legacy dialect handling | 6 | stress10,30 (Draft4 integers); stress42 (Draft7 dependencies); stress32 (Draft6); stress43, control17 (2019-09) | Missing compatibility adapters targeted by the policy. Static supported fragments only; preserve original dialect semantics. |
| Object oneOf without an established exclusivity proof | 3 | stress31,36,40 | Current branch boundary, not ordinary oneOf unsupported. Additional local exclusions may help, but arbitrary overlapping-object subtraction was not promised. |
| Interacting same-instance composition | 1 | stress25 | Selected exclusion. Do not silently relax to gain a benchmark pass. |
| Unique item domains containing arrays | 1 | stress37 | Deferred collection domain under current policy. Hash equality alone does not provide the no-retry construction. |
| Backreference syntax | 1 | stress38 | Outside initial regex syntax. This particular finite capture may be regular and specializable; no general backreference support needed. |
| Unversioned dialect URI | 1 | control11 | Packaging/version pin required. Do not guess the dialect. |

Totals: **15 implementation/adaptation blockers, six current support-boundary blockers, one dialect-packaging blocker**. The three oneOf cases are candidates for safe local extensions, not a blanket recommendation to implement arbitrary exclusions. Some diagnostics currently conflate a missing proof/constructor with an unsupported combination; report the specific reason, not only the error enum.

## Completed foundations versus remaining work

| Area | Implemented and tested | Remaining gate |
|---|---|---|
| Compiler architecture | OCaml typed representations, normalization/reference analysis, lowering, versioned native artifacts | Complete supported combinations and unify precise rejection diagnostics |
| Value constraints | Finite choices, exact numeric domains, supported DFA strings and exclusions | Wider contract regression and targeted syntax gaps; no full-regex expansion |
| Structure | Deterministic JSON emission, supported object/presence/conditional choices, local intersections | Mixed/open objects, broader isolated consequences and exact intersections above |
| Collections and references | Bounded arrays/tuples, supported uniqueness/matching domains, static refs and bounded productive recursion | Remaining combinations within policy; no general array/object uniqueness expansion |
| Model/runtime contract | Persistent native execution, deterministic prompts, learned hole filling, local masks and generation limits | Original failure-case completion and budget stress tests; model failures stay explicit |
| Tooling | Workbench/task viewer, validators, CPU probes, GPU harness, four baseline families | Current-evidence UI consolidation; full benchmark adapters and reproducible sweeps |
| Serving/performance | Functional inference pilots and engine-neutral pieces | Production serving adapter, request lifecycle/batching validation, latency/throughput evaluation |

These are implemented slices, not blanket feature-certification checkmarks. Formal verification remains future work.

## Ordered roadmap and exit gates

| Priority | Work | Exit gate |
|---|---|---|
| 0 — Completion evidence now | Re-run already accepted original failure cases, including simple schemas, against unconstrained, XGrammar fixed/any-order and strict llguidance. Include JSONformer at the checkpoint. Freeze original tasks and use a small generation-budget sweep. | Per-case valid completion, invalid completion, compile rejection, token/wall limit and backend failure; exact outputs/traces. Show which historical failures reproduce or disappear with current versions. An explicit bounded failure is not a valid completion. |
| 1 — Finish the selected compiler contract | Implement the object, intersection, conditional and dialect gaps above in tested increments. Re-run unchanged44 and the existing development tasks after relevant changes. | Each intended-supported rejection is implemented or justified by an explicit policy rule. No weakening schemas, hiding rejected optional branches, or counting first-blocker removal as full acceptance. |
| 2 — Freeze correctness and coverage | Audit the complete cached corpora for Benchson, mdonigian, ExtractBench, JSONSchemaBench and SchemaBench. Start CPU acceptance screening immediately; retain unseen cases for final evaluation. Add invalid-instance, alternative-preservation and budget-boundary regressions. | Reproducible per-suite denominators, acceptance reasons, conformance oracle settings, hashes and original task inputs. No invalid-success defects in the activated regression suite; this is evidence, not a proof. |
| 3 — Serving and measured optimization | Complete one serving integration first; profile deterministic work, prompt/prefill overhead, value decoding and masks. Optimize measured costs, then test request batching/cancellation/isolation. | Correctness unchanged; reproducible single-request latency and concurrent throughput. No serving-efficiency claim from the current functional GPU harness alone. |
| 4 — Full paper benchmarks | Freeze implementation/model/configuration, then run held-out semantic/conformance evaluations and repeated performance measurements with matched baselines. | Auditable raw outputs, complete failure accounting, coverage/completion/semantic scores, latency/throughput and ablations. Development tasks are not held-out results. |

Priorities0 and CPU screening in2 do not wait for every constructor in1. Broad GPU sweeps and performance optimization should not precede the correctness checkpoint. Fresh billed GPU sessions require the project's explicit session authorization.

Do not spend the next implementation block on general backreferences, arbitrary overlapping oneOf, dynamic references, full array-valued uniqueness, another serving backend, or formal verification. Preserve these as declared exclusions/future work. The immediate objective is to finish the already selected contract and demonstrate valid completion on the original failure cases.

## Evidence

- [Original44 progress and source artifacts](headroom44_compiler_progress.md)
- [Original44 baseline construction matrix](../experiments/results/pilot_20261126_headroom44_baseline_construction/README.md)
- [PII exclusivity instances and mask replay](../experiments/results/pilot_20261126_headroom35_exclusivity/README.md)
- [Selected support policy](compiler_support_policy.md)
- [Separate30 GPU comparison](../experiments/results/pilot_20261126_gpu30/README.md)
