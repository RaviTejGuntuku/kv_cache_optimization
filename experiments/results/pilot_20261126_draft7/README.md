# Draft-07 compatibility and original-suite follow-up

Frozen GPU compiler/client source `e7109646`, artifact v21. The diagnostic GPU
backend remains the separately frozen compact-string v20 backend with native
mask patch `0cf07ff8`; the protocol supports the v21 dictionary decisions.
Twelve focused Linux tests passed before generation. The original schemas,
prompts and task manifest remain unchanged. No reference answers are supplied.

## Completed T04 GPU pilot

Raw artifacts were synced before independent validation. Both policies produced
schema-valid output without retries:

| Policy | Tokens | Seconds | Output |
|---|---:|---:|---|
| Conformance-only | 22 | 7.866 | `{"select":["CODEQL5","CODEQL5"],"ignore":{}}` |
| Source-grounded, concise | 4 | 1.473 | `{}` |

These are conformance passes, **not successful semantic extraction**. The schema
permits empty objects and does not require unique `select` entries. Neither live
output exercises a nonempty pattern dictionary. The CPU T04 reference replay
exercises the actual keys and values; the invalid-key probe is blocked.

## Full original-suite run

All 24 original tasks (19 generation and five expected compiler errors) are now
running with the frozen v21 compiler/client, conformance-only completion,
Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, reasoning off,
greedy selection, 2,048 model tokens, 8,192 output bytes, numeric profile of
16 significant digits and decimal orders −12 through 12, and no retries.
**Completed: 19/19 schema-valid generation results, zero invalid completed outputs,
zero failed generation requests, and all 5/5 expected rejection codes.** No retries.
Raw artifacts were synced before independent validation. Aggregate model output
was 2,108 tokens; elapsed row times sum to 1,423.934 seconds, including compilation
and serial hole handoffs. This is not warm serving throughput. Semantic quality
is separate, and optional-field omission can satisfy a schema without fulfilling
the task. Format mode follows the manifest (annotation unless explicitly stated).
Do not combine these results with older source-grounded completion counts.

## CPU checks

The first full regression run found one stale Draft-07 rejection expectation;
the regression now checks both the preserved source schema and generated value.
The corrected full run passed all **212 tests** in 163.811 seconds. A corpus reachability run completed all tasks
but its final binary-identity check detected a concurrent formatting rebuild.
It is retained as `reachability-invalidated-by-rebuild.json` and is not accepted
as a verified measurement. The fresh run completed with binary identity verified: **19/19 generation schemas compile**, all **77 probes** agree with the independent validator (**22 valid reachable, 55 invalid blocked**), and all five expected compiler rejection codes match. These are fixture reachability checks, not learned-model measurements or an exhaustive soundness proof.

## Later local supplemental audit (not the frozen GPU compiler)

The v22 typed-additional-value constructor and open-object dependency extension
(source `754a759d`) compile 11/25 supplemental schemas with explicit numeric
limits, correctly reject five designated cases, and leave eight constructor
gaps. D08 now has valid/invalid fixture reachability evidence. D13 remains
classified as an unexpected rejection against its unchanged legacy manifest:
it composes `allOf` with `oneOf` at the same instance, which the selected support
policy rejects. This discrepancy is recorded rather than changing its input or
quietly counting it as a supported case. The remaining eight gaps are D12, D14, D15, D16, D17, D18, D19, D24; consult the per-case summary for exact IDs and
errors rather than inferring coverage from feature names.

## Same-policy baseline follow-up

`baseline_pilot.py` waits for all 24 frozen v21 rows and the original-suite
completion marker, then stops the owned diagnostic backend and runs plain,
XGrammar fixed order, XGrammar any order, and strict llguidance serially on the
same model. It uses conformance-only prompts and the same 2,048-token cap. The
job has started as PID 58288; no baseline result is claimed yet. Workbench manual interaction
remains available, but GPU model calls are unavailable while this job owns the
GPU. The same authorized session's guarded deadline is 10:15 UTC; protection
remains enabled at $0.89/hour plus storage.

## Annotation-semantics supplemental audit

Source `3178276e` compiles 13/25 supplemental schemas with the same explicit
numeric profile: D16 and D18 now compile and pass their scoped CPU fixtures.
Five designated errors match; five cases still report constructor gaps. Two
legacy expected-success cases hit the current applicator-composition screen:
D13 (`allOf`/`oneOf`) and D14 (a type-separated license choice containing an
object-presence choice). D14 previously stopped earlier at a reference annotation;
removing that barrier exposes the composition screen. Its independent-choice
intent needs review against the screen's same-instance approximation. Neither
case is silently reclassified as a pass or removed from the manifest.

The first baseline launch exited before generating rows: the comparison CLI
implicitly selected its Qwen3-4B default, whose pinned weights were absent from
the offline cache. Its log is retained as `baseline-first-launch.log`. The
corrected launcher explicitly selects **Qwen/Qwen3-8B** and revision
`b968826d9c46dd6066d109eabc6255188de91218`, matching the completed native run.
The corrected process is PID 58472, with `baseline-pilot-pinned.log`; no earlier
partial results were overwritten or pooled.
