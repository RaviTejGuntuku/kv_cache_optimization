# Expanded development comparison: 72 frozen tasks

**This is a development suite, not heldout evaluation or a representative coverage estimate.** All 15 previous anchors are retained. Schemas, original prompts/context and upstream records are preserved; no schema rewrites or selection by new compiler/model outcomes occurred.

| Source stratum | Tasks |
|---|---:|
| BenchSON original create-by-description | 23 |
| mdonigian | 24 |
| Original headroom44 | 15 |
| Additional JSONSchemaBench D13 anchor | 1 |
| Authored contract stress | 9 |
| **Total** | **72** |

There are **45 original prompt tasks and 27 authored prompts**, and **63 original schemas plus 9 authored schemas**. This distinction matters: a headroom witness request is not an original semantic benchmark task. Existing prompts are retained exactly; the headroom prompt is the existing historical witness harness prompt. No new original ExtractBench task is claimed: available schema snapshots lack verified original document context.

Selection starts with the anchors, existing semantic contract cases, eligible original headroom cases, and existing targeted stress cases. Additional BenchSON tasks are selected by descending serialized schema size among records without explicit dialect declarations. This is an inspectable difficulty heuristic, not proof of logical hardness. Exact schema+input duplicates are merged, retaining all 93 source aliases. Different prompts on the same schema remain distinct tasks.

## Scope and failure cases

`exclusions.json` retains full excluded task records and reasons: 38 explicit non-2020-12 declarations (including custom/unversioned declarations), plus one invalid schema. These are source-candidate records, not necessarily unique schemas. Missing declarations use Draft2020-12. No legacy adapter is enabled merely because historical implementation code exists.

Every included task has `target_outcome=valid_task_completion`, including valid schemas that may be unsupported by our compiler. This keeps **all baselines enabled**. Historical compiler expectations live separately in `expected_compiler_support` and `historical_target_outcome`; neither is a fresh compile result. Invalid-schema cases are separate compiler-negative inventory, not generation failures. Tests include both valid and invalid instance probes; the model is asked for valid output, not an invalid fixture.

## Verification and reproducibility

`implementation.task_manifest.load_manifest` passes: 72 valid references and **224 saved instance probes**, with schema/input/upstream hashes verified. Original headroom source-file hashes also match their frozen manifest. `sources.json` records source-file hashes. Full tasks and upstream records are embedded, so running the frozen suite does not depend on the `/tmp` source snapshot used by `build.py`. Rebuilding does require those recorded source snapshots. No compiler sweep or GPU run was performed during assembly.

## Budget planning

Match the completed 15-task run initially: **8192 total generated tokens, 1024 per hole, 32768 output bytes, 128 holes, 32768 context tokens**. Six methods: ours, plain, XGrammar fixed order, XGrammar any order, llguidance and jsonformer. Preserve generation failures and rejections separately; never silently truncate source context. These are generation limits, not a compilation timeout.

The saved three-repetition 15-task run summed to 3010 seconds across requests. Linear extrapolation gives **80 minutes for one 72-task repetition**, or **4.0 hours for three**, excluding setup. Larger schemas, prompts and long-running baseline completions may exceed this estimate. These are planning estimates, not an authorized GPU session or measured new-suite runtime. Details are in `budget_estimate.json`.
