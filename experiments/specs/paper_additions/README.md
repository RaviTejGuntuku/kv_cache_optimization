# Completing the 60-task end-to-end selection

No new task scenarios, schemas or reference answers were authored. We imported
25 upstream mdonigian extraction tasks. This is 25 imported records: 17 net additions and eight
replacements of witness-only/weak-context requests in the previous selection.

## Main set

| Source | Tasks |
|---|---:|
| Benchson original create-by-description | 23 |
| mdonigian original extraction/contextual tasks with supplied facts | 37 |
| Total | 60 |

All 60 upstream IDs and all 60 exact schemas are distinct. mdonigian is a synthetic benchmark, not
production-collected records. No new generation results informed these additions.

| Primary structural group (mutually exclusive) | Tasks |
|---|---:|
| Logical alternatives, conditionals or collection constraints | 28 |
| Pattern/value constraints, outside the preceding group | 13 |
| Nested/list extraction, outside the preceding groups | 14 |
| Flat extraction controls | 5 |

These are structural groups, not measured difficulty labels. Flat schemas can
still have many fields. Feature-presence counts overlap: 18 if/then, 7 oneOf,
3 anyOf, 2 allOf, 32 pattern, 6 uniqueItems. Current compiler acceptance is not a
selection criterion; a policy rejection remains an end-to-end failure to answer.

## Newly imported semantic tasks

| IDs | Source task |
|---|---|
| M-eval-023 / 418 | Radio-contact logs from supplied observations |
| M-eval-042 / 052 | Telemetry/traverse facts with unique collection constraints |
| M-eval-098 | Bird flight sessions and nested measurements |
| M-eval-114 / 304 | Aquarium measurements; marine-water conditional fields |
| M-eval-192 | Apiary inspection records |
| M-eval-208 | Original patterned extraction task |
| M-eval-219 | Paleontological finds with unique records |
| M-eval-253 | Precision-scoring UAV record with conditional fields |
| M-eval-262 / 277 | Clearcut/shelterwood harvesting records |
| M-eval-267 / 284 / 293 | Vessel inspections, variant selection and required reports |
| M-eval-272 | Gold watch: hallmark/karat alternatives and unique complications |
| M-eval-276 | Cheese batch: interacting rind and pasteurization conditions |
| M-eval-286 | Kombucha: herbal ingredients and juice-sweetening branch |
| M-eval-296 | Brisket record with multiple conditional requirements |

## Five replacements for the PDF tasks

| Upstream ID | Source-dependent extraction | Constraints |
|---|---|---|
| eval-269 | Vintage watch alloy, provenance and service history | Pattern, conditional fields |
| eval-274 | Nymph fly hook, materials and bead size | Pattern, if/then/else |
| eval-283 | Competition fly measurements and bead material | Pattern, conditional fields |
| eval-287 | Reef tank measurements and biological filtration | Pattern, oneOf, conditionals |
| eval-324 | Kombucha production, carbonation and temperature control | Pattern, anyOf, conditionals, static ref |

All five are unchanged upstream text prompts, schemas and reference outputs from
mdonigian. They replace E-research-01 through E-research-05 at the user's request.
No PDFs or extracted PDF text remain in the main selection. This gives up the
multi-page scientific-document stratum; do not claim long-document evaluation.

## Verification and remaining work

- All 25 imported and all 60 selected reference values validate under the recorded
  schema policy (Draft 2020-12, format annotation).
- All 25 imported mdonigian prompts and schemas are preserved unchanged.
- No imported upstream task ID duplicates an existing selected task.
- The old witness-like tasks removed are T02, T05, T08, T18, T16, S02, T07 and T13.
  Reasons remain in `review_selection.json`; source catalogs are untouched.
- Source-grounded tasks need semantic assertions independent of schema validity.
  Task-specific paraphrase and ordering rules must be pinned before execution. Reference validation does not prove
  every gold fact correct. Existing candidate scoring is not called finished.
- No GPU runs launched. Prior development exposure is not erased by selecting
  these tasks; do not claim a representative or held-out sample.

`build.py` reproduces the fixed imports using a pinned upstream dataset URL.
`summarize.py` checks reference validity, IDs and computes the displayed breakdown.
