# Autonomous JSON-generation completion goal

Agreed scope: user request of 2026-11-29, corrected explicitly to reject M-eval-287 and T20. This supersedes the earlier narrower
optimization goal and its three deferred rejection cases. Entry point for the
implementation agent: this file, then STATUS.md. The active goal must retain this
entire scope across turns; finishing a convenient slice is not completion.

## Success priorities — user clarification, 2026-11-30

1. Schema-valid successful completion is the primary objective. For admitted
   supported tasks, establish the conformance and bounded-completion contract under
   explicit execution limits. Track all scheduled tasks: configuration refusals,
   runtime failures and deadlines are not successful completions.
2. Demonstrate latency advantages on some meaningful task classes, while reporting
   the entire frozen suite and matched successful-output timing. Overall latency
   superiority is not required. Preserve separate cold and reusable-artifact costs.
3. Semantic accuracy remains a measured guardrail. Trailing XGrammar is acceptable;
   semantic parity is no longer a completion requirement or the sole optimization
   objective. Fix evidenced context/interface defects, but do not keep tuning a
   frozen dataset merely to maximize its score. No numeric acceptable-regression
   threshold has been agreed; report residual errors and tradeoffs explicitly.

CPU tests or absence of invalid completed outputs alone do not establish the full
completion guarantee. A token/context bound does not guarantee a wall-clock deadline.
Performance claims require matched settings; do not select tasks by observed wins.
This clarification supersedes earlier semantic-first priorities below and in the
optimization workflow. Existing frozen manifests and raw results remain unchanged.

## Acceptance means completion — clarification, 2026-11-30

The user-facing acceptance boundary is admission of a specific request, not merely
successful schema compilation. Admission includes the schema, source/task, linked
model/tokenizer, prompt mode, and declared execution limits. Reusable schema
compilation alone must not be presented as acceptance of every future request.

- Before acceptance: reject unsupported schemas or report that completion cannot
  be guaranteed for this execution configuration (including context overflow).
  A conservative refusal is allowed; do not claim it proves unsatisfiability.
- After acceptance: produce a complete schema-valid document within the certified
  generation limits. Every permitted model choice must preserve a feasible bounded
  continuation; local validity without eventual completion is insufficient.
- Accepted requests that hit context exhaustion, generation-budget exhaustion,
  constructor dead ends, or invalid output violate the intended contract. They
  must not be reclassified as acceptable failures or hidden by dropping rows.
- An external wall-clock cutoff does not establish a token-bound violation, but
  the resulting incomplete request is still not successful completion. Backend
  outages/cancellation are separately reported execution interruptions, not valid
  completions; progress of the serving backend is an explicit guarantee assumption.

Report admission coverage separately from valid completion among admitted requests,
with all-task outcomes retained. Target: 100% valid completion among admitted
requests, subject to the stated backend-progress assumption. Early context refusal
is acceptable and must not be confused with an accepted request failing later.
These are requirements, not a claim that the current implementation proves them.

## Universal adversarial completion gate — 2026-11-30

User clarification: AOT admission must certify valid completion even for an
adversarial learned hole-filler. Existence of a satisfying witness is insufficient.
For every reachable runtime state and every model action permitted by the local
mask/menu, a schema-valid continuation must remain within the remaining certified
answer and context budgets. A finite progress measure must ensure completion even
when the filler always prefers extending its answer or taking the longest branch.
EOS may be forced only at an accepting local state; forced termination must never
truncate an invalid value. Deterministic plan transitions must preserve global
feasibility, not merely local value validity. The adversary cannot bypass masks.

AOT checks and runtime invariant enforcement jointly discharge this contract.
Adversarial tests must use the production plan/masks and include delayed EOS,
longest branches, repeated collections and other supported interactions. Passing
sampled adversaries is regression evidence, not a proof over every allowed action.
Report which invariants are established and which are unverified. A wall-clock
observation cutoff is separate from token/context boundedness and still counts as
an incomplete experiment result; do not rename it successful completion.

## Priority and sequence

1. Checkpoint relevant project changes on main and push to origin, preserving
   unrelated work and remote changes. Mark unfinished checkpoints honestly.
2. Complete the root-cause audit in ROOT_CAUSE.md before further implementation.
   Analyze existing failures and actual context delivery; distinguish observations,
   hypotheses and tested causes. Existing fixes are hypotheses until model-tested.
3. Implement exact general mechanisms covering the six in-scope old rejections and explicit rejection of M-eval-287/T20, per
   SUPPORT.md, and repair semantic-loss mechanisms. Schema correctness remains a
   non-negotiable invariant; successful bounded completion is the primary target.
   Repair evidenced semantic defects without requiring semantic superiority.
4. Build and freeze a NEW 60-task extraction suite exercising the declared feature
   set, especially verified baseline gaps, per EXPERIMENT.md. Keep the old60 as
   a separate regression cohort; never overwrite its manifest or results.
5. Run ours-only improvement pilots using saved old-ours/XGrammar/llguidance/plain
   correctness as reference on matching tasks. Expand ours-only checks before fresh
   comparison. Once improvement is evidenced, compare ours against XGrammar with
   jump-forward ON and any_order=False. Apply this staging to new60; no historical
   baseline claims for new tasks lacking saved outputs. Prioritize valid completion,
   then performance; measure semantic accuracy throughout. Retain versioned cohorts.
6. Deliver reproducible results, website, source commits, measurements and an honest
   comparison against optimized baselines. No publication/superiority guarantee.

## Priority clarification: serving migration

User clarification, 2026-11-29: SGLang migration (including the requested Strata
kernel investigation) is SECONDARY. First restore the support rule in SUPPORT.md,
improve semantic validity on the existing workload through measured interface/prompt
experiments, and finalize a new workload exercising the supported JSON features.
Do not block these on the serving migration. Retain the current Transformers path
for initial semantic pilots. SGLang/Strata work remains requested follow-up; do not
claim it is implemented or that HiCache kernel flags prove the exact Strata path.

## Autonomy and reporting

Make routine implementation, debugging and experimental decisions autonomously.
Parallel agents may work only on disjoint owned paths. Keep the root-cause gate
before code changes; agents can analyze in parallel without implementing.
Report a compact progress checklist at every turn boundary. During active work,
provide meaningful updates at least every minute; during GPU studies provide
aggregate completion, correctness and timing about every10minutes, and immediate
updates for failures, resource events or completion. Record the same milestones in
STATUS.md. Do not merely promise future reports or create a polling automation.

Use the active goal to continue work. Ask the user only for required resource
approval, genuinely missing information, or a major change in scope. No new GPU
session is authorized by this document. Apply AGENTS.md session/guard rules.

## Completion gates and evidence

| Gate | Required result |
|---|---|
| G0 Repository | Relevant changes committed to main and pushed; remote verified; unfinished work labeled |
| G1 Root cause | All27 original semantic failures and8 rejections classified with evidence; context delivery audited; scorer issues separated; experiments ranked |
| G2 Support | Six acceptance targets compile, prepare, disk-load and generate conforming outputs; M-eval-287 and T20 are rejected by general structural rules under declared production execution settings; general rules and negative tests, no task-ID shortcuts |
| G3 Interface | Continuous-prefix candidate and reasonable prompt controls tested; exact wire/KV handoff, optional fields, enums, branches and lists covered; confirmed engine defects have regressions |
| G4 Workload | Frozen60 extraction tasks with provenance, source-answer rubrics and feature/constraint activation matrix; any sourcing gap explicitly resolved with user before claiming full coverage |
| G5 Evaluation | Ours-only improvement evidenced first, then same-model fresh ours versus XGrammar(jump-forward ON, any_order=False); historical other baselines labeled; semantic and schema outcomes separate; all scheduling outcomes and measurements retained; completion and timing evidence reported, with residual semantic errors assessed |
| G6 Delivery | Website and figures verified, source/configs/results reproducible, final accounting and resource cleanup, final commits pushed |

Do not declare success from CPU acceptance alone, schema validity alone, fewer tokens
from omitted facts, or a smaller selected task cohort. Six acceptance targets and two expected rejections remain the support contract,
not a claim that general arbitrary uniqueness/interactions are tractable. If a case
needs broader scope, show the exact obstruction and proposed constructor; do not
silently keep the old exclusion. Residual semantic errors may be accepted under the
2026-11-30 priority clarification; document their extent and evidence without
claiming semantic parity. Performance wins are not permission to alter scoring
or substitute easier workloads. No fixed invented pass threshold overrides these
requirements. Report residual model errors honestly; do not attribute every error
to the harness without evidence.
