---
name: json-generation-optimizer
description: Finish and optimize the JSON schema compiler and generation engine in kv_cache_research through root-cause analysis, semantic-correctness regressions, feature-covering extraction workloads, and fair measured comparisons. Use for this project's autonomous goal, not unrelated GPU work or manufacturing benchmark wins.
---

# JSON generation optimization

Project: `/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research`.
Read AGENTS.md, docs/optimization/GOAL.md and docs/optimization/STATUS.md first.
The 2026-11-29 GOAL.md supersedes the old goal: six original rejections are acceptance targets; M-eval-287 and T20 MUST be rejected
under the user-corrected independently-constructible-branches rule. A NEW feature-
covering60 extraction suite is required; do not substitute old60 for the new suite.

## Workflow

1. Preserve and commit relevant work on main; push without overwriting remote work.
   Do not bulk-stage unrelated deletions/results. Label unfinished checkpoints.
2. Finish docs/optimization/ROOT_CAUSE.md's audit before further implementation.
   Investigate every original semantic failure, actual context/KV delivery and all
   rejections. Treat engine/interface causation as a hypothesis until evidenced.
3. Follow docs/optimization/SUPPORT.md for the exact support boundary: six acceptance cases and two
   expected structural rejections. No task-ID shortcuts, dropped constraints, convenient-witness pruning,
   arbitrary compilation-time/plan-size/state cutoffs or reduced-profile claims.
4. Implement the semantic remedies selected by the audit. Test continuous JSON
   prefix and justified prompt alternatives. Preserve exact sampled JSON spelling,
   real KV continuity, initial source context, optional-field alternatives, enums,
   conditional choices and source-faithful list lengths. Do not mistake a buffer
   or prompt renderer for an integrated generation interface.
5. Initial GPU runs are OURS ONLY, measured against saved old-ours and historical
   baseline correctness on matching tasks. Do not rerun baselines before improvement
   is demonstrated. Then run fresh ours versus XGrammar with jump-forward ON and
   any_order=False; historical timing is not a fair matched timing comparison.
   Follow docs/optimization/EXPERIMENT.md to source/freeze new60 and run pilots,
   compare, diagnose, fix, regress and repeat. Optimize semantics before latency;
   schema conformance and explicit completion/failure remain invariants.
6. Publish verified results on the website, commit coherent changes and update the
   ledger at every turn. Completion requires every gate in GOAL.md, not a small
   passing fixture, scripts ready to run, or merely describing residual defects.

## Experiment integrity

- Old raw results and manifests immutable. New code/configs/suites have separate
  identifiers. Frozen development-exposed tasks are not held-out evaluation.
- Use upstream extraction tasks first. Provenance, source-answer rubrics and active
  feature coverage required. Ask about explicit adapted supplements if upstream
  tasks cannot cover a feature; do not disguise authored tasks as benchmark tasks.
- Never select tasks by measured wins, leak references to generation, weaken
  scoring to hide bugs, repair outputs silently or hide retries. Timing repetitions
  are not retries or independent semantic trials. All outcomes remain reported.
- Optimized baselines require actual XGrammar jump-forward and audited llguidance
  forced-token execution. Package/model/hardware/settings must be recorded and fair.
- Compile/link/load/setup/prefill/decode/mask costs and compiler/generator/artifact
  memory are separate. Fresh document KV; retained within document. Artifact reuse
  is not KV reuse. No invented removed mass on forced spans without sampled logits.
- Scorer ambiguity is reviewed symmetrically from source evidence; original scores
  stay visible. Genuine model errors may remain, but do not blame the model for
  untested context, mask, truncation, option-mapping or interface defects.

## Autonomy, reports and resource boundaries

Continue local implementation/testing without repeated permission for routine work.
Parallel agents only with disjoint owned paths; parent integrates. Before root-cause
exit, agents analyze rather than implement. Preserve unrelated workspace changes.

At every turn boundary report gates N/7, changes/evidence, active work and next
step. During active work provide concise meaningful updates at least every minute;
GPU study summaries about every10minutes plus immediate failures/completion.
Keep STATUS.md durable. Do not create periodic automations to poll this goal.

New billed GPU sessions require explicit specific approval under AGENTS.md and the
platform skill. No authorization from this goal alone. Keep lifecycle guard active,
sync raw data to the Mac before analysis, and stop resources at authorized limits.
Ask only for resource authority, missing essential information or a major scope
change. If measured semantic regressions persist after tested remedies, seek an
explicit scope decision rather than declare success by documenting the problem.
