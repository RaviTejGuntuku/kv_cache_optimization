# Frozen v24 Linux staging checkpoint

Source commit: `38cec03176ba92037b2ae4affe4f73a4baacb272`.
Remote snapshot: `/root/kv_cache_research/v24-38cec031-snapshot`.
Pod: `hkxyslvwqschyg` (RTX 4090, $0.89/hour plus storage).

The tracked source archive was transferred and SHA-256 verified on both hosts:
`faae6e09959ce553aee1f7958ef40a444bb58c10e3921370d4f603527c926396`.
It includes the compiler/runtime, prompt utilities and the unchanged primary,
supplemental and targeted task manifests. No local build products were copied.

OCaml and C++ Release builds completed successfully. The focused Linux CPU smoke
suite passed **38 tests in 71.697 seconds**: finite JSON choices, field-presence
alternatives, numeric conditionals, static references, typed additional fields,
and annotations. Raw build and test logs were synced to the Mac before this
summary. These are CPU tests on the GPU host, not learned-model results.

Linux binary SHA-256 values:

| Binary | SHA-256 |
|---|---|
| compiler | `b6526dffe3141a0bcfd94c365f9e9e3117b4de5095c4ef19991da4cdb3cd6cae` |
| schema-runtime | `5aa707699f38ee9d069294d537b540f5e42c48b6c2f3cc745e80d7dc3cc527c3` |
| mask-server | `5350a9a27a5284fb396150b5704301ec0c5fcbccd91f0f342d7984743f79f575` |

At this staging checkpoint, follow-up process **61744** is verified live and
waiting for baseline process **58472**. `followup.py` checks the completed
96-row same-policy baseline artifact, starts its own pinned Qwen3-8B server,
then runs all 24 unchanged primary tasks with native masks, conformance-only
completion, no retries, 2,048 total model tokens, 8,192 output bytes and the
existing decimal profile. It stops its owned server on completion or failure.
No v24 GPU completion result is claimed yet.

The lifecycle guard stays enabled; the same authorized session's safety deadline
was extended through maintained tooling to **2026-11-26 11:00 UTC**.

The staging build and CPU checks overlapped the v21 baseline run. Its correctness
outcomes remain usable, but its timings must not support a serving-performance
comparison because of this concurrent host work. Production serving efficiency
still requires a separate controlled experiment.

The initial follow-up exited before task execution: its 180-second readiness
deadline expired after weight loading, before the server reported ready. The
owned backend was terminated. `startup-timeout.log` preserves this infrastructure
failure. The follow-up runner now allows 600 seconds for initialization; this
does not retry any model answer or change the frozen compiler/runtime.

The restarted runner reached readiness and began task execution. A partial raw
artifact was synced before independent revalidation: `partial-analysis.json`
confirms T01–T12 are all schema-valid (12/12 completed generation tasks, zero
invalid outputs). The run was still executing T13 at this checkpoint. This is
partial evidence, not a completed 24-task result. The later local persistent
runtime/workbench changes are not present in this frozen snapshot.

## Completed GPU result

The frozen v24 run completed all 24 original tasks. After syncing the raw JSON
and logs to the Mac, `analyze_interfaces` independently revalidated all rows:
**19/19 schema-valid generations, zero invalid documents, and 5/5 expected
compiler errors**, with zero generation retries. Total model output: 2,108 tokens.
The pinned Qwen3-8B revision, compiler/runtime hashes and conformance-only policy
match the staged identity. Evidence: `full-conformance.json`, `full-analysis.json`,
`followup.log`, `hole-server.log`. The earlier partial files remain checkpoints.

This matches v21's primary-suite conformance. Same-policy baseline generation
counts remain plain 19/19, XGrammar fixed/any-order 19/19, strict llguidance 11/19.
No improvement over XGrammar on these 19 generation targets is claimed. The
initial startup timeout remains recorded separately from generation outcomes.
