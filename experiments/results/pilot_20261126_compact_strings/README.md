# Compact bounded-string mask pilot

The frozen baseline is source `b8319001`, artifact v20, with only the native
mask implementation and its tests patched from `0cf07ff8`. The separate v21
pattern-dictionary compiler is deliberately excluded from this comparison.

The Qwen3-8B vocabulary probe compiled `maxLength: 2000` with an 8,192-byte
budget in **2.442 seconds**, including client startup, with **66,380 KiB** peak
child RSS. The original v20 request timed out after 600 seconds and process
inspection observed approximately 10 GB RSS. This is a mask-preparation
comparison, not a model throughput comparison. Raw probe logs were synced before
analysis. An accidental initial probe launched the copied old executable before
linking finished; it was stopped after confirming its executable had been
replaced. Its measurements are not used here.

Local validation: all **206 Python tests passed** in 155.235 seconds. Eight
focused Linux tests also passed. Exhaustive small-vocabulary checks compare
allowed tokens at every reachable prefix against an independent enumeration of
canonical JSON strings, decoded character counts, byte budgets and token budgets.

The GPU rerun uses unchanged original T08, the same Qwen3-8B revision, greedy
selection, reasoning off, no retries, conformance-only policy, 2,048 model tokens,
8,192 output bytes, and the same explicit numeric profile as the failed run.
Status: **1/1 schema-valid completion**, independently revalidated after raw
artifacts were synced to the Mac. T08 used 124 model tokens, no retries, and
263.623 seconds total (including compilation and all serial holes). Every
previously completed `(target, wire)` pair exactly matches the earlier timed-out
run. The final `/field_notes` hole completed in 3.830 seconds, including 0.089
seconds of mask preparation, emitting `"Field notes content here."`. The standalone
probe above includes process startup and vocabulary loading, so its timing is
not directly the same quantity as the per-hole preparation measurement.

This establishes recovery of one completion failure, not aggregate superiority
over the baselines. Original source-grounded plain and XGrammar runs already
completed this task; strict llguidance rejected its `uniqueItems`. Those runs
use a different completion policy and are not pooled with this ablation.

The same authorized GPU session remains protected by the lifecycle guard; its
deadline was extended to 2026-11-26 09:15 UTC (03:15 Central) for subsequent work.
The model backend remains available to the local workbench through the SSH tunnel.
