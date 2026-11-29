# v31: combined distinct items and matching requirements

Parent: `e85d34f9`. This checkpoint connects the shared AOT cost planner to typed `Distinct_matching` plans and native `distinct_matching_array` execution. Both compiler and runtime require `value-plan-v31`; older artifacts/runtimes fail the version gate explicitly.

| Check | Result |
|---|---|
| OCaml build/unit tests and native builds | Passed |
| Final full Python regression | 419 passed, 618.115 seconds |
| Sanitized new feature tests | 7 passed, 72.890 seconds |
| Sanitized updated record regression | 1 passed, 23.752 seconds |
| Frozen primary preflight | 24 expected task outcomes, 77 probes passed |
| Supplemental preflight | 6 expected task outcomes, 14 probes passed |
| Unchanged isolated feature audit | All 26 examples compile |
| Workbench HTTP smoke | Distinct array completed; duplicate answer rejected |

The new tests compare 800 small array/budget/count cases with an independent validator, preserving feasible values and orders. Additional checks cover numeric predicates, exact completion reservations, capacity exhaustion, selected-predicate prompts, native token masks, whole-record uniqueness, and rejection of forged overlaps, capacities, and costs. The record test checks 24 permutations of three distinct records. The native mask handoff completes without retries.

The first full run is retained in `regression-before-expectation-update.log`: 418 tests, one error from an obsolete assertion expecting unique matching records to be unsupported. It was replaced by bounded positive/negative runtime checks, retaining the optional-field and multi-field rejection tests. No compiler/runtime change was made for this test correction. The two full-run timings are not a performance comparison.

`primary-preflight.json`, `supplement-preflight.json`, and `policy-audit.json` record matching compiler hashes. The preflights also record the native runtime hash. Task manifests/provenance are unchanged: the supplemental set still comprises five unchanged whole schemas with authored requests and one explicitly extracted subschema. CPU preflight is candidate reachability and expected compilation/rejection evidence, not model generation. HTTP cases are independent manual-answer sessions, not retries.

The 26-example audit is not full support-policy certification. Mixed-type matching unions, optional matching fields, richer record predicates, and other documented combinations remain outside the current constructors. No new benchmark coverage percentage, GPU comparison, baseline advantage, or serving-performance improvement is claimed. New billed GPU session approval remains pending.

See [the construction and reservation argument](../../../docs/unique_matching_construction.md) and [remaining contract work](../../../docs/compiler_contract_remaining.md).
