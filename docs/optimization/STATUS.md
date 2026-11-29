# Autonomous JSON-generation optimization status

Updated2026-11-29. New goal contract: [GOAL.md](GOAL.md).
The old seven gates and three-case deferral are superseded by the current specs.

## Current stage

Gates **0/7 verified** under the revised goal. Stage: repository synchronization
and complete root-cause analysis BEFORE more implementation. No GPU is running
or approved for this new cycle. Implementation agents stopped at user's request;
restart only under the new root-cause-first workflow.

- [ROOT_CAUSE.md](ROOT_CAUSE.md): evidence, full27-failure audit and actual context/KV checks.
- [SUPPORT.md](SUPPORT.md): ALL8 original rejections are targets, including T20/M284/M287.
- [EXPERIMENT.md](EXPERIMENT.md): NEW feature-covering60 extraction tasks, unchanged old60 regressions, semantic-first evaluation and instrumentation.

| Gate | State |
|---|---|
| G0 main committed/pushed/verified | In progress: relevant source checkpoints committed; initial push rejected because remote has four additional commits; integrating without force push |
| G1 complete root-cause audit | Initial findings documented; full output/context audit pending |
| G2 all8 cases supported end to end | Three nested cases pass small-profile CPU tests; production profile and other cases unresolved |
| G3 semantic interface | Append-only token buffer tested; native prefix exposure checkpoint builds but not end-to-end verified; string reserialization seam unresolved |
| G4 new60 extraction feature coverage | Not selected; old60 retained unchanged |
| G5 measured semantic optimization | Not run for new implementation; no improvement claimed |
| G6 reproducible delivery/site/resources | Incomplete |

## Frozen baseline evidence

experiments/results/20261129_targeted60_l40s, Qwen3-8B reasoning off,
three timing repetitions, four L40S workers, no document retries.
Schema-valid counts out of60: ours52, XGrammar54, llguidance31, plain57.
Development-audited semantic pass/fail/unscored: ours25/27/8, XGrammar43/13/4,
llguidance22/9/29, plain47/13/0. Not blind held-out scores.
XGrammar jump-forward was NOT enabled; KV retained within documents only.

Evidence links:
- experiments/analysis/notes/targeted60_semantic_root_causes.md
- experiments/specs/targeted_semantic60/tasks.json and manual_review.json
- experiments/results/20261129_xgrammar_feature_gap_cpu/results.json

## Recent implementation checkpoints (not full-system completion)

- b06df71f0 numeric spelling: 33 relevant tests plus OCaml tests passed.
- 4f54cce7f explicit extraction capacity/disk round trip:10tests passed.
- caec2faea same-controller nested trees:9tests and OCaml tests passed on small
  profile; M293 production profile failed after188seconds, cause unconfirmed.
- 27a6db4e5 append-only stream buffer:4tests, actual cached Qwen3-8B tokenizer
  round trip succeeded with one chat turn. Not yet integrated into live generation.
- af065f5df forced-token adapters:7tests passed; serving-loop integration pending.
- edf37694e native prefix checkpoint: C++ build passes; opt-in path is unfinished
  and must be reviewed/tested before use. This is preservation of interrupted work.

## Next actions

1. Resolve remote main divergence and push reviewed project/spec checkpoints.
2. Produce full semantic-failure/rejection issue table and context delivery audit.
3. Only then resume constructor/interface implementation, CPU-first.
4. Source/freeze new60, prepare an informative pilot, request GPU session approval.

## Historical iteration log (earlier scope; superseded where it conflicts)


### Cycle0 — workflow setup
- Created discoverable/versioned skill and active goal; no GPU launched.
- Confirmed baseline evidence and prioritized failures; gates deliberately remain0/7.
- Independent workflow review tightened Gate5: a worse semantic pilot cannot be called finished by documenting limitations.
- Numeric-spelling implementation agent active, restricted to numeric compiler code/tests; parent owns integration and ledger.
- Next: numeric regression fix; string boundaries; stream integration and baseline forced-token APIs.

### Cycle1 — numeric completion and extraction capacity
- Committed numeric trailing-zero fix `b06df71f0`: ordinary numeric masks accept
  equivalent spellings including `1.050`; canonical uniqueness domains unchanged.
  Evidence: 33 numeric/collection/conditional Python tests and OCaml dune runtest pass.
- Targeted60 protocol v2 now records an explicit completion policy, defaulting to
  4096 wire bytes for unbounded strings; library defaults and old results unchanged.
  Regression proves a long source string is reachable through freshly prepared
  and disk-loaded native masks, and blocked under the former256-byte allowance.
  Ten tests pass: test_extraction_capacity and test_targeted60_experiment.
  This increases declared capacity; it does not guarantee arbitrary source lengths.
- Same-controller nested-conditional implementation is under CPU verification.
  Original benchmark compilation is being allowed to finish without an artificial
  rejection timeout; expensive numeric lowering may require profiling.
- Gates remain0/7: continuous-prefix stream and real-model evidence are still pending.
  No GPU launched. Next: runtime prefix handoff and optimized baseline integration.
