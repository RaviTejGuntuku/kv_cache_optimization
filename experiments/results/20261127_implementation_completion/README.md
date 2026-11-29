# Implementation completion checks — 27 November 2026

These are **local CPU compilation and regression checks**, not new GPU generation results. The frozen GPU replay remains unchanged at 365 finalized attempts, four interrupted attempts, and 511 unstarted attempts. Its separate three-case post-fix run is not substituted into the primary experiment.

## Compilation checkpoints

All checkpoints use the same 44 effective Draft 2020-12 replay schemas, 32,768 output bytes, 16 significant numeric digits, decimal orders −12 through 12, and 128 recursive calls. Compilation has no time cutoff. Each audit freezes a copy of the executable before starting; metadata records its SHA-256 and the manifest hash. Per-case records include schema hashes, diagnostic details and elapsed CPU-host wall time.

| Checkpoint | Compiler source | Compiled | Change from baseline |
|---|---|---:|---|
| `headroom-before` | `661b9741` | 31/44 | Baseline |
| `headroom-after` | `80745c7b` | 33/44 | stress33 and stress34 accepted; no lost acceptances |
| `headroom-final` | `d1feb9dd` (includes `8350cabb`, `162e2047`) | 34/44 | Also stress42 accepted; no lost acceptances |
| `headroom-release` | `e1827976` (includes `9a700f1a`) | 34/44 | Same acceptance; stress39 reaches its separate regex gate |

`headroom-final` is the checkpoint before the subsequent capacity optimization and local forbidden-field normalization. Its original name and measurements are retained for reproducibility. `headroom-release` is the final implementation snapshot for this pass.

The stress42 checkpoint took 156.73 seconds to compile. A process sample identified distinct-string capacity counting as the hot path. This is not evidence of SAT search or exponential conditional-path enumeration. Timings are single local runs with concurrent work, not controlled performance measurements.

The release uses exact byte-transition multiplicities and reusable count arrays. stress42 then compiled in 37.77 seconds; summed compiler-process wall time for all 44 schemas changed from 185.07 to 69.13 seconds. These observations are preliminary local timings, not a hardware-controlled performance claim. An independent unsaturated Zarith recurrence checks the optimized saturated counts on generated and real regex DFAs, including integer-overflow boundary cases.

## Remaining checkpoint rejections

| Tasks | Reason |
|---|---|
| stress25 | Same-instance applicator composition is outside the selected policy. Same-operator union flattening could be a future exact extension. |
| stress30, stress31, stress36, stress40 | Actually overlapping `oneOf` branches, outside the current disjoint-partition constructor. Accepting a branch without excluding the others would be unsound. |
| stress37 | Uniqueness over array-containing item domains is excluded. |
| stress38 | Backreference syntax is excluded. This particular finite-capture expression could be expanded into a regular expression; the rejection is not a claim that this specific language is nonregular. |
| stress39 | A conditional-group consequence includes a supported single-field exclusion that the group normalizer did not yet reduce. Implementation gap at this checkpoint. |
| stress44 | Controller is an unrestricted string. Enumerating only the named event types would discard valid unknown-type instances. |
| control10 | Unique records are open to arbitrary extra values; the selected record-uniqueness constructor requires closed records. |

In the release, stress39's forbidden-field consequence is supported. It now rejects farther downstream at `#/properties/cluster/anyOf/2/properties/compounds/items/properties/chem_struct/pattern`, with `Identity escape pending`. The source contains `\@`, also identified by the independent regex preflight as incompatible with the experiment's Unicode ECMA regex oracle. The source schema was not rewritten and stress39 is not counted as compiled.

These rows classify source schemas, not merely error-code labels. In particular, `CONSTRUCTION_UNAVAILABLE` does not mean the schema is unsatisfiable.

## Reproduction and other suites

Final verification: **664/664 Python regression tests passed in 322.73 seconds**, and `opam exec --switch=default -- dune runtest --root implementation` passed, including the new exact capacity oracle. `python-tests-release.log` and `ocaml-tests-release.log` preserve the runs. The prior intermediate combined build passed 659 tests; the final run includes the subsequent exclusion and website tests. No compiler source changed during either completed verification run.

The final expanded/contract release audit checks 96 schema/profile pairs. Every raw compiler response, including its entire plan or rejection diagnostic, is byte-identical to each of the three preceding frozen snapshots. This verifies stability on those cases; it is not a proof of arbitrary-schema equivalence.

Build with `opam exec --switch=default -- dune build --root implementation`, then run `implementation/audit_replay_compilation.py --compiler implementation/_build/default/compiler/compile.exe --output <fresh-directory>` using the project Python environment. Executables are local artifacts and are not versioned; rebuild from the recorded revision and verify the recorded hash when reproducing exactly.

The [expanded/contract audit](../20261127_completion_expanded/README.md) records unchanged 69/72 acceptance on expanded72 and 19/19 generation schemas plus five correct expected rejections on contract24 with the explicit numeric profile. It preserves before/after source hashes and raw compiler responses.

The [feature audit](../../../docs/compiler_feature_status_20261127.md) distinguishes tested constructors, explicit exclusions and unfinished system work. Production serving integration and asserted-format adapters are not claimed complete. Passing CPU checks does not establish model completion within a token/time budget.

The results website at `http://127.0.0.1:8771/headroom-replay` keeps current CPU coverage separate from the frozen GPU side-by-side comparison.
