# Compiler compatibility checkpoint — 2026-11-26

Implementation commit: `915ecd11`. All44 original schema bytes are unchanged and hash-verified. Array-containing record uniqueness remains deferred. No new GPU session was started.

## Measured progress

| Metric | Before this work | Current |
|---|---:|---:|
| Original44 compiled | 22/44 | **29/44** |
| Stress schemas compiled | 6/24 | **10/24** |
| Controls compiled | 16/20 | **19/20** |
| Historical constrained-decoder failure schemas compiled | 9/29 | **14/29** |

All previously accepted schemas remain accepted. Compiler acceptance is not valid model completion.

## Newly accepted originals

| ID | Schema |
|---|---|
| benchmark-stress-27 | Root iAgree schema. |
| benchmark-stress-32 | Recommended Sequence |
| benchmark-stress-33 | o21226 |
| benchmark-stress-43 | oscem-schemas |
| benchmark-control-09 | o69744 |
| benchmark-control-11 | Nx generator schema (unversioned) |
| benchmark-control-17 | Fighter Schema |

## Implemented slices

- Checked Draft6 and static Draft2019 adapters, preserving each draft’s reference semantics.
- Draft7 field-presence dependencies; richer schema dependencies still reject.
- A dialect-invariant object/string fragment for unversioned schemas; no version guessing for other schemas.
- Open pattern dictionaries with exact AOT extra-key complements and exact prompt metadata.
- Exact single-choice sibling intersections, retaining the specialized presence constructor.
- Disjoint required string-tag proofs using existing DFAs; no new regex syntax or runtime solver.

## Verification

- 444 full Python tests passed at the corrected sibling-intersection checkpoint.
- The final regular-tag proof passed30 focused tests; OCaml tests passed.
- 19 saved valid/invalid instance probes across six newly accepted originals all matched their independent oracles.
- Two additional rich Recommended Sequence probes passed: regular courses, electives and nested course alternatives are reachable; an inconsistent course tag is blocked.
- These are scripted reachability/enforcement tests, not model inference. Fixture inability to select a branch can report MODEL_BACKEND_ERROR; that is not a measured model failure.

The first normalization candidate regressed presence-only choices. It was corrected before promotion; the failed diagnostic and passing rerun are retained separately.

## Baseline comparison

Cached baseline construction results remain applicable: the44 source hashes and pinned baseline options/versions are unchanged. They are not new generation measurements.

| System | Original44 construction |
|---|---:|
| Our compiler | 29/44 |
| XGrammar0.2.8, fixed order | 43/44 |
| XGrammar0.2.8, any order | 43/44 |
| llguidance1.9.1, strict | 24/44 |
| Unconstrained | N/A: no schema compiler |

The PII mask replay was repeated after the compatibility/open-dictionary changes: our two valid alternatives remained reachable and neither invalid instance was reachable; both XGrammar modes allowed both invalid documents through EOS; strict llguidance rejected construction. This is a constraint-enforcement distinction, not a model error rate.

Termination must be reported separately from successful completion. A capped failure does not count as a valid completion, and a universal completion advantage over XGrammar has not been established by these CPU tests. The next authorized GPU checkpoint should include the14 now-compilable original failure cases, including simple schemas, and multiple output budgets.

## Remaining first blockers (15 schemas)

| Schema | Current first blocker |
|---|---|
| benchmark-stress-10 | Draft-04 integer lexical semantics in finite or composed domains pending |
| benchmark-stress-25 | Same-instance applicator composition is outside the initial policy |
| benchmark-stress-26 | Pattern dictionary with named/required fields requires a combined constructor |
| benchmark-stress-30 | Draft-04 integer lexical semantics in finite or composed domains pending |
| benchmark-stress-31 | oneOf branches lack a proved type, required-tag or closed-key partition |
| benchmark-stress-12 | oneOf branches lack a proved type, required-tag or closed-key partition |
| benchmark-stress-20 | Only required-field consequences implemented |
| benchmark-stress-36 | oneOf branches lack a proved type, required-tag or closed-key partition |
| benchmark-stress-37 | Unique item domains containing arrays are outside the initial policy |
| benchmark-stress-38 | Backreferences and numeric escapes pending |
| benchmark-stress-39 | Applicator sibling intersection pending |
| benchmark-stress-40 | oneOf branches lack a proved type, required-tag or closed-key partition |
| benchmark-stress-42 | Applicator sibling intersection pending |
| benchmark-stress-44 | Applicator sibling intersection pending |
| benchmark-control-10 | Canonical record must be closed |

The three remaining applicator/sibling failures involve conditional groups. Removing their first blocker may expose a policy exclusion; do not count them as promised future passes or relax the composition boundary silently. Remaining object oneOf failures also require specific exclusion proofs, not generic acceptance.

Next constructor priorities: required/named keys with pattern dictionaries, supported isolated conditional consequences, remaining open-record combinations, and checked Draft4 integer contexts. Preserve the declared composition, uniqueness and regex exclusions. Broader corpus screening and original-case completion testing need not wait for every constructor.

## Artifacts

- [Final44 compiler audit](../experiments/results/pilot_20261126_headroom44_regular_tags/summary.json)
- [Original instance replay](../experiments/results/pilot_20261126_headroom44_sibling_intersections_fixed/examples_replay.json)
- [Rich course-selection probes](../experiments/results/pilot_20261126_headroom44_regular_tags/sequence_probes.json)
- [Repeated PII baseline replay](../experiments/results/pilot_20261126_compatibility_headroom35/mask_replay.json)
