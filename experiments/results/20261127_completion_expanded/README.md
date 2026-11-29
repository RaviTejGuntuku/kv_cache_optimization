# CPU compiler audit: expanded72 and contract24

This audit measures **compilation acceptance only**. It does not run a model or establish runtime validity, semantic quality, termination, or end-to-end speed. Schemas are supplied unchanged, including dialect declarations. The root agent separately audits the effective-2020-12 headroom corpus.

The after compiler is frozen at `80745c7b39905566f2e78583936571f7f368c0d6`; `metadata.json` records its executable hash, every compiler source hash, manifest hashes, and generation profiles. The before compiler is frozen at `661b9741`; corresponding provenance is under `before/`. These snapshots isolate the optional-record contains, Unicode regex literal escapes, and obsolete-keyword annotation changes. Later source changes are not included.

| Suite/profile | Generation schemas compiled | Expected failures correctly rejected |
|---|---:|---:|
| Expanded72; 32,768 output bytes, numeric profile | 69/72 total schemas | Not separately categorized here |
| Contract24; 8,192 output bytes, numeric profile | 19/19 | 5/5 |
| Contract24; 8,192 output bytes, no numeric profile | 7/19 | 5/5 |

The numeric profile allows 16 significant digits and decimal orders from -12 through 12. Recursion uses the compiler default of 128 calls. No compilation deadline is applied. Each task runs in a fresh compiler process; elapsed times are one-shot local CPU measurements, not a timing comparison with previous GPU experiments.

## Remaining expanded72 rejections

| Task | Code | Schema location | Exact reason |
|---|---|---|---|
| T20 | UNSUPPORTED_COMBINATION | `#/properties/hives` | Unique item domains containing arrays are outside the initial policy |
| benchmark-stress-31 | UNSUPPORTED_COMBINATION | `#/properties/data/items` | oneOf branches lack a proved type, required-tag or closed-key partition |
| benchmark-stress-40 | UNSUPPORTED_COMBINATION | `#/properties/input/oneOf/0/properties/message/properties/image/properties/sbom_info` | oneOf branches lack a proved type, required-tag or closed-key partition |

These are current proof-policy boundaries, not evidence that these individual schemas are intrinsically computationally hard. The declared current policies must be expanded before calling these implementation defects.

The default contract profile additionally rejects twelve generation tasks (T05, T08–T11, T13–T19): eleven report a pending general numeric interval constructor, and T09 reports a pending general multipleOf constructor. All twelve compile with the explicit numeric profile used by the experiments. They are not regressions caused by these patches.

Contract24 expected errors are T20 (array-containing record uniqueness), T21 (invalid array-valued `items`), T22 (unsupported lookaround), T23 (same-instance applicator composition), and T24 (missing nonlocal reference). Exact codes, paths, messages, and raw compiler responses are saved per task.

## Exact before/after comparison

`comparison.json` compares all 120 identical schema/profile pairs between frozen commits `661b9741` and `80745c7b`. There are **zero acceptance changes, zero acceptance regressions, and zero changed rejection diagnostics**: expanded72 remains 69/72; contract24 numeric remains 19/19 generation schemas plus five correct rejections; contract24 default remains 7/19 plus five correct rejections. Today's three fixes are exercised by focused regression tests and other corpora, not by acceptance gains in these suites. Run `python3 experiments/results/20261127_completion_expanded/compare.py` to regenerate this comparison.

## Historical comparison and reproducibility

Against `experiments/results/20261126_expanded_gpu/full-8192.json`, expanded72 retains all 69 previously compiled schemas and the same three rejections: zero acceptance regressions and zero acceptance gains. Manifest, per-schema hashes, output-byte budget and numeric profile match. Prior acceptance is inferred from successful generation or an actual runtime trace, distinct from claiming a new generation result.

The historical contract numeric readiness snapshot reported 15/19 but omitted its byte-budget metadata; it is not a strict matched comparison. The old default contract report embeds six matching compiled source schemas; all six remain accepted. Its other rejected rows lack source hashes, so no strict full-suite historical claim is made.

Run `python3 experiments/results/20261127_completion_expanded/audit.py` from the repository root with the hash-matching executable at `compiler.exe`; run `before/audit.py` for the before executable. Build executables from the recorded commits with `opam exec --switch=default -- dune build --root implementation`, then copy `implementation/_build/default/compiler/compile.exe`. Executables remain local and are not versioned. Full responses are gzip-compressed without changing their contents; decompressed SHA256 is recorded. Each result includes source schema, profile, process exit status, stderr, exact error, and elapsed time.

An initial audit harness attempt stopped after a task lacking optional `upstream_id` caused a metadata KeyError. Its outputs/log are retained in `initial-harness-error/`; the harness was corrected and the complete CPU-only audit restarted. This was not a model retry or compiler failure.

## Final combined compiler check

`final/` freezes source commit `d1feb9dda9bc5868f06617db58c4de7e5fe8b019`, including `8350cabb` (regular intersections and conditional counts) and `162e2047` (isolated conditional groups). Its executable SHA256 is `e14cd8014f3214157e828756c82552ff32937dc6aed26fe88ad0def7775d2d5e`. The final audit reruns expanded72 and the numeric contract24 profile, preserving all exact schemas and limits.

**Expanded72 remains 69/72; numeric contract24 remains 19/19 generation tasks plus 5/5 expected failures.** Across all 96 comparisons against each of the two earlier snapshots, there are zero acceptance changes, zero acceptance regressions, and zero changed rejection diagnostics. The default no-numeric contract profile was not rerun in this final pass. `final/comparison.json` contains both exact comparisons; `final/metadata.json` records all source hashes.

No compilation timeout was applied. These remain CPU compilation results, not generation results or performance claims. Other compilation/test processes were active, so final elapsed times should not be used as a performance regression comparison.

## Release check after capacity optimization

`release/` freezes `e182797627d9c130a9968cff1a2108de6bb1bc06`, including exact DFA transition-multiplicity counting (`9a700f1a`) and forbidden-field normalization inside finite conditional groups (`e1827976`). Compiler SHA256: `78051405284353a4b3ea2eacccb15986cb05ea857b2f846a8e34e3cb8ebf66ff`.

All **96 raw compiler responses are byte-identical** to each of the three earlier snapshots, verified through decompressed response hashes. Thus expanded72 remains **69/72**, and numeric contract24 remains **19/19 generation tasks with 5/5 expected failures**; zero acceptance or diagnostic regressions. This checks complete emitted artifacts, not acceptance alone. `release/comparison.json` contains all three comparisons.

The optimization groups byte transitions sharing a destination, retaining their exact multiplicity, and reuses the dynamic-programming arrays. It adds no cutoff or approximation. Its independent OCaml test compares complete histograms against unsaturated arbitrary-precision counting on 60 seeded DFAs, five real regex DFAs, and boundary cases up to `max_int` saturation. Existing capacity/cost tests also pass. Release audit timings were collected concurrently with other test processes and are not a controlled performance comparison.
