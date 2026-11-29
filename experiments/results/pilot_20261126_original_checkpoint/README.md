# Original-suite scalar-interface checkpoint — November 26, 2026

This is a development checkpoint, not a held-out evaluation. All 24 task schemas
and original prompts are unchanged. The suite contains 19 generation tasks and
five expected compiler failures. No retries or repairs are performed.

## Frozen scalar run

`ours-concise.json`: compiler/client source `d9a6c339`; native runtime copied from
`fd349667` (the minimization change is OCaml-only). Shared frozen backend:
`b532d6fe`, Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`.
Concise prompts, reasoning off, greedy generation, 2,048 total model tokens and
8,192 output bytes. Numeric profile: 16 significant digits, orders −12…12.
Grouped record filling is disabled. Raw data was synced before independent
validation. All 24 task IDs are present exactly once.

| Outcome | Tasks |
|---|---|
| Schema-valid completed documents (11/19) | T01, T02, T03, T06, T10, T13, T14, T16, T17, T18, T19 |
| Compiler gaps (4/19) | T04: legacy dialect; T05: integer uniqueness; T08/T09: record uniqueness |
| Runtime rejected declared-key collision | T07 |
| Model reported missing evidence | T11, T12, T15 |
| Correct expected compiler failures (5/5) | T20–T24 |

No completed document failed independent schema validation. This is **not**
19/19 successful generation: returning an error is a task failure on a generation
target. T03, T14 and T19 are schema-valid but fail source-fact checks. T01 and
T06 pass those checks. T07 invents an unsupported count before the later key
collision; it does not meet the missing-evidence policy. T12 falsely abstains on
an explicitly requested generated identifier. Other tasks do not yet have full
semantic rubrics, so schema validity must not be described as factual correctness.

This concise-interface checkpoint does not replace earlier prefix-interface
results: prefix passed the earlier T12 and T14 pilots. Prompt variants are
separate conditions; do not combine each task's best variant into one system run.

## Source-policy follow-up

`source-policy.json`: client source `94c4f32f`, same compiler/runtime/backend and
limits, concise prompts, three tasks. A reusable instruction clarifies that
explicit requests to create values remain permitted within extraction tasks,
without authorizing invented measurements. It does **not** resolve these cases:
T07 still ends in a key-collision error; T11 and T12 still abstain. This failed
follow-up is preserved separately and is not substituted into the original run.

## Completed frozen baseline comparison

`baselines.json` and `baselines-pilot.log` were synced to the Mac before independent
validation (`baselines-analysis.json`). All 96 task/system pairs are present.
Same pinned Qwen3-8B revision, greedy decoding, reasoning off, and 2,048-token
whole-document budget. This run uses the frozen `minimized-v15-snapshot` adapter;
it is not a measurement of production serving throughput or forced-span skipping.

| System | Valid completed documents / 19 | Invalid completed outputs | No document |
|---|---:|---:|---:|
| Plain | 19 | 0 | 0 |
| XGrammar fixed key order | 19 | 0 | 0 |
| XGrammar arbitrary key order | 19 | 0 | 0 |
| llguidance strict | 11 | 0 | 8 |

Strict llguidance rejected T04 (`oneOf`), T05/T08/T09 (`uniqueItems`), and
T06/T07/T12/T13 (`if`/`then`/`else`). These results do not establish an overall
completion advantage over plain or XGrammar. Compiler acceptance, forbidden-token
mask probes, completed-output validity and semantic accuracy remain separate
measurements. The current v18/v19 implementation has not yet received a fresh
full-suite live run; do not substitute its local coverage into this scorecard.

The five designated compiler-error tasks are reported separately in raw data.
They are not additional generation wins, and baseline error strings need not
match our compiler's error codes. The interactive model backend remains reserved
for the queued collection comparison before restoration.


## Current CPU fixture reachability

`v20-reachability.json` records all 24 compilation outcomes and 75 instance probes
on the 18 supported generation schemas: 21 valid instances reachable, 54 invalid
instances not produced, no mismatches. T04 remains `UNSUPPORTED_DIALECT`; its two
probes are not executed. All five designated compile-error codes match. The
compiler/runtime hashes were checked again at the end of measurement.

This is scripted fixture steering with canonical serialization and
oracle-assisted branch selection, not a learned-model measurement or exhaustive
soundness proof. Original schemas and instance values are unchanged. The first
report, `v20-reachability-initial.json`, is preserved: three valid probes failed
because the fixture driver supplied numeric aliases such as `598.0` instead of a
wire in the constructor's numeric language. The final run fixes the harness,
not the compiler or live model output. Both reports retain their source commits
and binary hashes. No schema was weakened to pass the probes.
