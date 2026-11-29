# Expanded72 CPU preflight

All72 frozen development tasks were compiled sequentially against a local frozen compiler, new cases before15 anchors. Limits match the planned GPU run:32768output bytes,128recursive calls,numeric profile16significant digits/orders[-12,12]. Binary and manifest hashes are in metadata.json. No schema edits, model calls, automated timeouts or manual interruptions occurred.

**69/72 compiled; all69 artifacts were accepted by the native runtime and reached need_input or success with an empty answer stream.** This checks loading/structural validation and the initial handoff, not complete model-driven generation or formal soundness. Three explicit rejections remain: T20(array-containing uniqueItems domains), benchmark-stress-31 and benchmark-stress-40(oneOf branches without a proved exclusive partition). No unresolved runs and no native artifact failures.

Every result was saved incrementally to results.jsonl; progress.log preserves execution order. Large artifacts were discarded after hashing and native initial-state checks. Timings are local CPU preflight observations, not comparable to GPU end-to-end timing. summary.json contains aggregate timing/artifact statistics and exact rejection diagnostics. Source manifests and source hashes refer to the separately committed72-task suite.
