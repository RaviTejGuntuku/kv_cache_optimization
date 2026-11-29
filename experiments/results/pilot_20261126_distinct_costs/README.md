# Shared distinct-value cost planning

Parent: `fc638f69`. This checkpoint implements the AOT cost planner needed for disjoint unique matching partitions and uses it in the existing ordinary `uniqueItems` constructor. It does **not** enable nonfinite `uniqueItems` + `contains`; that combination still fails explicitly pending artifact/runtime integration. Artifact format remains v30.

| Check | Result |
|---|---|
| OCaml build and unit tests | Passed |
| Distinct-cost exhaustive oracle | 163,800 table-entry comparisons; exit 0 |
| Existing uniqueness integration tests | 11 passed, 5.012 seconds |
| Sanitized uniqueness integration tests | 11 passed, 34.323 seconds |
| Full Python regression | 411 passed, 275.394 seconds |

`unit.json` records the compiled unit-test hash, compiler hash, exit code, and a local unit-test duration. The comparison count comes from the six-by-six domain pairs, five lower bounds, five upper bounds, 26 budgets, and seven item counts encoded in the test. Its short local duration is not a compiler/serving performance benchmark.

The planner computes exact minimal completion costs from capacity histograms in linear time in histogram sizes plus the item bound. It does not enumerate accepted values or select an output assignment for the model. Tests cover empty/finite partitions, varying lengths, inconsistent bounds, budget exhaustion, tied alternatives, and insufficient histogram saturation. Existing integration tests verify distinct-value reachability, duplicate rejection, budgets, and masks after switching constructors to the shared planner.

`direct-joint-inventory.json` is a read-only reanalysis of the cached array-keyword audit. None of its 312 recorded schema rows has explicit same-path `uniqueItems` and `contains`. This does not resolve reference/composition interactions or constitute a fresh source-corpus scan. No benchmark coverage gain is claimed.

No fresh 30-task preflight, GPU run, or baseline comparison was performed for this checkpoint. The immediately preceding boundary checkpoint retains the latest 30-task/91-probe preflight evidence. Combined matching/uniqueness support remains incomplete; see [the integration design](../../../docs/unique_matching_construction.md).
