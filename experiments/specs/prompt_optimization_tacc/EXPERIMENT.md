# Deterministic prompt optimization and frozen comparison

Authorized by the user's direct request to use an automatic optimizer, evaluate
templates on the development12 and original60, then compare four systems/models.
This is implementation authorization. Platform update: user selected RunPod for
optimization/follow-up tests and TACC for the frozen final comparison. A specific
RunPod billed session still requires approval before provisioning.

## Stage A: actually optimize, then measure transfer

Use the real GEPA library with our evaluator adapter, not a renamed manual grid.
GEPA may change generic instruction text only. Export a versioned JSON template
bundle; serving uses a pure deterministic renderer, never a prompt-rewriting LLM.
Preserve source facts, field paths/descriptions, available options and their
mapping, answer contracts, masks, dependency order and completion policy.
Schema-invalid successful output disqualifies a candidate; fail loudly and keep
the evidence. No repaired answers or document retries.

Initial candidates: unoptimized schema-visible questions, unoptimized hidden
questions, GEPA-optimized visible and hidden questions. Select at most two winners
before full confirmation. Keep prefix experiments separately labeled: the existing
whole-document frontier is not a value-only prefix hole interface.

Freeze task identity/family-aware train and validation partitions within original60
before optimization, excluding the fixed12 from optimizer training. Both are
development-exposed; neither original60 nor new60 is claimed to be held out.
Use semantic pass as the primary metric, source-grounded diagnostic feedback for
reflection; preserve source-review and automatic verdicts separately. Exact-output
review corrections cannot automatically transfer to different future outputs.
Train references are evaluator/reflection inputs only, never generation inputs.
Reject task-ID-conditioned templates, code changes and answer-bearing examples.

Start with Qwen3-8B and a small GEPA metric-call budget (pilot12, search120) to
validate real integration. Search budgets bound optimizer work, not schema support.
Use a local reflection model on Vista; no paid API dependency. Record optimizer
version, seed, candidate ancestry, evaluation counts and all rejected candidates.
Evaluate fixed12 across all four models, then selected candidates on original60.
Report best observed plus matched-task comparisons, never extrapolate12 to60.

## Models and contexts

Pinned Qwen3-8B BF16, Qwen3-14B BF16, Mistral-7B-Instruct-v0.3 BF16,
Mistral-Nemo-Instruct-2407 NF4 (the user-approved smaller substitute). Use catalog
pins; verify NF4 on Vista ARM/GH before claiming readiness. No silent substitution
if unsupported. All generation reasoning off, greedy, mask2 for ours, no retries.
Measure every actual rendered prompt with its actual tokenizer and record remaining
context against the certified maximum hole allowance; never silently truncate source
or conversation. Per-token context checks remain enforced. This does NOT yet
guarantee a full-hole context reservation: shrinking the allowance requires matching
completion-mask changes, and rejecting by its maximum would exclude short valid
answers. Report exhaustion/risk separately and select templates using observed headroom. Templates have a modest text budget; do not invent
a universal safe context bound based on template length alone. Keep full source
once, append prior answers, and record real KV reuse within each document.

## Stage B: freeze, then compare

Primary intended workload: new feature_coverage60_candidate (scoring integration
must pass first). Original60 remains a separately reported development cohort.
This choice is explicit and can be steered by the user before the freeze.
Four models x four systems (ours, XGrammar any_order=False with actual jump-forward,
llguidance, unconstrained) x60 tasks x2 artifact conditions =1920 document
evaluations per timing repetition. Start with one repetition; size any additional
timing repetitions from the measured pilot. No repeated answer selection.

Cold: fresh compilation/linking, artifact load/setup, generation, validation timed
separately. Cached: reuse compiled/tokenizer-linked artifact but fresh mutable
matcher/generator per document. Fresh document KV always; within-document reuse
for holes stays enabled. Unconstrained has no grammar artifact: mark compilation
not applicable, not a cache speedup. Include disk-load vs in-memory startup as
separate measured components, not silently pooled conditions.

Audit baseline forced-token APIs with actual emitted deterministic spans. If
jump-forward is not truly executed, block the baseline comparison. Use one
compilation thread for XGrammar. Hardware/precision consistent across systems for
each model, with independent schema/semantic scorers and no schema rewrites.

Metrics: semantic validity, schema validity, both, rejection, runtime/error/context/
deadline taxonomy; compile/link/load/setup/prefill/decode/validation wall time;
generated/forced tokens, per-token removed probability mass and blocked argmax;
compiler/generator RSS, artifact disk bytes and resident memory. Forced spans with
no logits have no fabricated removed mass. Save exact prompts, outputs and hashes.
Five-minute generation ceilings remain explicit censoring; repeated loops are
preserved, not retried. Allocation cutoffs are administrative, separate failures.

## Platform update and lifecycle gates

The first TACC pilot job1180916 was cancelled while pending, at the user's
request to move follow-up work to RunPod. No model evaluations ran. Use the same
GEPA/renderer/split contract on RunPod, preserving hardware/software provenance;
the existing driver module name does not imply that results were measured on TACC.
Proposed RunPod session: two matching GPUs with at least48GB each, at up to
$2/hour/GPU plus storage, up to4hours, lifecycle guard enabled. Start with
a real GEPA pilot; after verifying raw artifacts locally, parallelize candidate
search/validation across workers. Evaluate fixed12 on four models, then original60
confirmation for selected candidates. Never select winners on the final new60.

The section below records the original TACC pilot plan and applies to future
TACC smoke tests, not an instruction to resubmit the cancelled optimization job.


First planned allocation: one node, gh-dev, one hour, only after local tests,
authenticated SSH, pinned-image availability and runtime checks. State node count,
partition and runtime again immediately before submission and report job ID.
Project AGENTS.md permits authorized agent submissions and supersedes older skill
prose requiring manual submissions. The user still builds/publishes any new image.

Pilot uses real workload tasks and real optimizer reflection/evaluation, with
small/large contexts, optional/list/category decisions, artifact reuse and baseline
forced-token smoke checks. A mock optimizer test is not a model optimization run.
No full allocation estimate before pilot wall times and queue status are known.
Print useful progress; save immutable raw measurements remotely, sync and verify
on Mac before producing authoritative analysis. Do not overwrite existing cohorts.

Current blocker: fresh TACC MFA requested. Implementation can proceed locally.

Pilot details:35 optimizer-training tasks,4 validation tasks,12 screen tasks.
Exact-schema families and all Benchson Kubernetes tasks are grouped; this is a
limited family heuristic, not a proof of broad domain independence. Seven additional
related tasks and two negative controls remain confirmation-only. The pilot optimizes
only initial_instruction so its small budget tests an active component; later bundles
may expose typed stems. GEPA reward is automatic confirmed semantic pass, with
unknown/review verdicts zero rather than falsely correct. Review winners separately.
