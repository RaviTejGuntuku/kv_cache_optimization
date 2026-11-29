# Expanded GPU comparison — development run

The frozen 72-task suite is in `experiments/specs/expanded_comparison/tasks.json`. Six systems: ours/full,plain,XGrammar fixed,XGrammar any-order,strict llguidance,and JSONformer. One repetition per task/system: 432 expected measurements. This is a broad first pass, **not warm-latency medians or heldout evaluation**.

The approved session resumed RTX 4090 pod `liz35xa7714j2u` at 2026-11-27 05:18:44 UTC, capped at two hours and $0.89/hour plus storage, lifecycle guard enabled. Root container dependencies were rebuilt; model files persisted. Current compiler/runtime sources were built before the run and remain frozen during measurement.

Limits: 8192 generated tokens/document,ours 1024/hole,32768 output bytes,128 holes,32768 context tokens. Numeric profile 16 significant digits/orders[-12,12]. JSONformer retains native array-length 10 and string/number 256 token limits plus upstream numeric retries. No outer document retries. Compilation has no fixed timeout. Raw metadata identifies exact versions,binary/source hashes and cache modes.

## Setup and pilot

Native builds and OCaml tests passed. The Linux Python run passed 575 of 578 tests; three website tests failed only because historical artifact fixtures were not yet transferred. After restoring those fixtures, all three passed (`setup-fixture-rerun.log`). Both logs are retained; no test expectations or generation code were changed to resolve the missing files.

The two-task pilot completed 12 measurements and was independently validated locally. Our system passed both T07 and B-kb_831_Normalized. Plain and both XGrammar modes passed both. Strict llguidance rejects T07 conditionals; JSONformer rejects B-kb_831_Normalized nullable type. These pilot results are separate from the full evaluation and are not additional independent task successes.

## Full run

The full run started after pilot validation. `full-8192.json` is synced incrementally from the GPU. `comparison-summary.json` and its Markdown companion are generated locally only after syncing raw data, with independent validation and explicit missing rows. Pending/unrun cases are not failures, successes, or zero-time results. The website exposes the report without carrying over older 15-task results.

XGrammar native compiler warnings are retained in `full.log`; the Python row’s `warnings` list does not capture every native stderr warning. For example, stress-12 logs a oneOf-to-anyOf fallback while still producing a valid document in the observed attempt. Successful validation of that output does not establish exact grammar enforcement.

## Session cutoff — 2026-11-27

The approved two-hour session ended with 388/432 final measurements saved.
The experiment was terminated at approximately 07:16:45 UTC to allow verified
artifact synchronization and GPU shutdown before the 07:18:44 UTC deadline.
The active attempt was `B-sp_18_Normalized / llguidance`; it has no final row
and is unmeasured, not a schema failure. The remaining 44 cells are unmeasured.
The lifecycle tool verified artifact synchronization and stopped pod
`liz35xa7714j2u`; its status was subsequently confirmed as `EXITED`.
The report and website contain partial single-pass timing and correctness
results. They are not warm-cache measurements or complete-suite aggregates.

## Authorized continuation — November 27

The user requested relaunch and completion. The previous pod had been deleted;
resuming two existing RTX 4090 pods failed for lack of capacity. A replacement
RTX 4090, `zhcarojqdwv9ku`, started at 12:09:24 UTC at $0.89/hour plus storage,
with lifecycle guard enabled and a two-hour deadline of 14:09:24 UTC.
The compiler, runtime, mask-server, recorded runner sources, manifest, model
revision and package versions match the first session exactly. Saved Linux
binaries were restored rather than rebuilding or changing generation behavior.

`session1-388.json` preserves the original 388 final outcomes. The continuation
runs only the 44 missing cells: two methods on B-sp_18_Normalized and all six
methods on the last seven tasks. Separate raw files and logs preserve process
boundaries. The merged report labels each row with its measurement session and
checks configuration equality and duplicate cells before publication. Process
caches restart between shards, so timings are neither uniformly cold nor warm.
The first remote reporting smoke test ran before analysis files finished
syncing and failed import; the test was rerun after transfer completion.

## Completed results

All 432 cells completed and were independently validated on the Mac. The live
website was checked in-browser: it shows the complete report and all 72 tasks.
GPU artifacts were synchronized and verified with zero remaining differences;
the lifecycle tool stopped the replacement pod at approximately 12:59:48 UTC,
and the API subsequently reported EXITED. The guard remains enabled.

| Method | Valid | Invalid | No document |
|---|---:|---:|---:|
| Ours | 68 | 0 | 4 |
| Unconstrained | 63 | 9 | 0 |
| XGrammar fixed order | 65 | 1 | 6 |
| XGrammar any order | 69 | 1 | 2 |
| llguidance strict | 39 | 0 | 33 |
| JSONformer | 17 | 0 | 55 |

Our failures: T20 (array-containing record uniqueness), benchmark-stress-31 and
benchmark-stress-40 (object oneOf without an implemented exclusivity proof),
and B-o30146 (128-hole runtime limit). No higher-limit rerun replaces that failure.
XGrammar any-order therefore has one more valid completion in this selected set;
we do not claim an across-the-board coverage or validity win.

`aggregate.md` and `aggregate.json` contain provenance-stratified validity and
pairwise timings restricted to tasks where both systems produced valid outputs.
Baseline/ours ratios of summed times are 1.254 for fixed-order XGrammar (62 paired
tasks), 1.106 for any-order XGrammar (66), 1.311 for llguidance (38), and 0.735 for
unconstrained (61). Outputs differ in content and length; these single-pass
measurements across session boundaries are not equivalent-work or warm-serving
speedups. Failure timing is excluded from these comparisons.
