# Cumulative schema-scope coverage

2026-11-24. Supersedes interpreting the key-only or three-feature screens as total
coverage. Counts are for 5,223 cached originals, joined by benchmark, ID and hash.
No schemas or constraints were rewritten or dropped.

## Overall screen

| Benchmark | Total | Candidate: passes current screens | Excluded by recorded scope | Needs review |
|---|---:|---:|---:|---:|
| Benchson | 150 | 123 | 2 | 25 |
| mdonigian | 500 | 405 | 86 | 9 |
| ExtractBench | 5 | 5 | 0 | 0 |
| JSONSchemaBench test | 2,855 | 2,464 | 38 | 353 |
| SchemaBench Complex subset | 888 | 637 | 59 | 192 |
| SchemaBench Escape local | 825 | 559 | 77 | 189 |
| Total | 5,223 | 4,193 | 262 | 768 |

**Candidate is not certified accepted.** No compiler has established satisfiability,
all feasible continuations, or completion within configured limits for these rows.
Excluded means outside the conservative syntactic scope screen, not unsatisfiable.
If a row has any exclusion it is counted once as excluded, even if it also needs
review for other features. Consequently the three columns are mutually exclusive.

## All recorded decisions: treatment in this audit

| Decision | Treatment |
|---|---|
| Reject interacting `allOf`/`anyOf`/`oneOf` composition | Join existing field-footprint rejection/review screen; not a lexical nesting ban. |
| Reject `$dynamicRef` | Reject explicit occurrence in a schema-bearing node, including definitions. Legacy `$recursiveRef` needs review. |
| Conservative conditionals | Join the recorded §9.1 finite-controller/isolated-consequence screen. Broader AOT architecture did not itself revise this scope decision. |
| Numeric assertions in target scope | `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, and `multipleOf` do not trigger exclusion. Exact arithmetic and numeric generation are implementation obligations (§17). |
| Reject overlapping key rules | Join local pattern/pattern and declared-key/pattern overlap audit. Cross-reference/composition interactions remain a limitation. |
| Defer general object uniqueness | Exclude explicitly unrestricted object items, open object shapes and clearly general object constraints under `uniqueItems`; keep explicit finite enums. Closed required independent primitive fields are candidates. Ambiguous/ref/composed shapes and other collection uniqueness go to review. |
| Restricted string languages | Regular-looking syntax stays candidate; backreferences/lookarounds/extended groups go to review because the exact regex compiler profile is unfinalized. This is not a claim that every such expression is nonregular. |
| Restricted matching-item construction | Simple finite/type/string predicates stay candidate. More complex `contains` domains need review. The earlier audit found no direct conjoined same-array `contains` groups; hidden interactions are not certified. |
| Static recursion with internal limits | NOT rejected merely for recursion. Older reference/composition review flags remain pending; finite completion and budget feasibility have not been proved. |
| Internal array/string/output limits | No numeric limit has been selected; do not invent budget-based rejection counts. |
| Preserve alternatives; primary one-shot plan; retries as optional experiment | Execution contracts, not additional keyword exclusions. A retry experiment does not automatically expand the selected schema subset. |
| Remaining feature families | General negation, unevaluated locations, dependencies and explicit format-assertion vocabularies trigger review where scope is unfinalized. No new exclusion policy is inferred. |

## What drives exclusion?

Counts below overlap; they MUST NOT be added together.

| Restriction | Schemas flagged |
|---|---:|
| Outside conservative conditional syntax | 156 |
| General object uniqueness screen | 80 |
| Declared-key/pattern overlap | 21 |
| Interacting applicator composition screen | 12 |
| Pattern/pattern overlap | 8 |
| `$dynamicRef` | 1 |

Numeric assertions are now in target scope following the user's clarification.
The earlier exclusion was a mistaken interpretation of "out of scope for now" as
an implementation ban. This update supersedes the earlier overall totals.

- Exclusions fall from 1,251 to 262.
- Of the 989 rows recovered, 814 become candidates and 175 still require review.
- All five ExtractBench schemas now pass the current scope screens.
- mdonigian has 405 candidates, 86 excluded, and 9 requiring review. Its largest
  remaining exclusion is the recorded conservative conditional syntax (84 rows;
  per-reason counts overlap).

For example, ExtractBench research's `number_of_pages` allows integers 1–1000.
This is now targeted directly, with the original bounds preserved. No constraints
were dropped from benchmark originals. Restoring numeric support does not
implicitly relax the other composition or collection restrictions.

## Corpus examples and reproducibility

| Benchmark | Candidate example | Excluded example | Pending example |
|---|---|---|---|
| Benchson | `o12087` | `anywork-ac-1.0`: outside_conservative_conditionals | `o2256`: composition_or_reference_review |
| mdonigian | `eval-001` | `eval-064`: outside_conservative_conditionals | `eval-032`: review_unique_item_shape |
| ExtractBench | `research` | None | None |
| JSONSchemaBench test | `Github_easy/o46527` | `Github_hard/o32451`: outside_conservative_conditionals | `Github_easy/o89223`: composition_or_reference_review |
| SchemaBench Complex subset | `128technology_interfacemaps_devicemap-schema.json` | `2lambda123_wsp-digital-dtvutilities-magda_json-schema.json`: general_object_uniqueness | `7flash_daohacks-fractal_vm-filler-schema.json`: composition_or_reference_review |
| SchemaBench Escape local | `0` | `9`: general_object_uniqueness | `4`: composition_or_reference_review |

Run `.venv-structured-gen/bin/python -m benchmarking.grammar_headroom.audit_cumulative_scope`.
[Machine-readable results](cumulative_scope_audit.json) retain each row's SHA-256,
all exclusion reasons, review reasons, and schema paths. Refer to the prior
composition, conditional and key audits for their detailed evidence.

Limits: schema-bearing syntax is scanned, including definitions and dead branches;
no general reachability analysis, full reference resolution or feasibility proof.
Unknown extensions such as `_uniqueItems` are not silently assigned standard
keyword semantics. Original dialect migration is not certified. Some fixed-shape
object and scalar uniqueness details remain candidates/review rather than a
fully specified generator algorithm. The unchanged old reference screen can
overstate pending work because bounded static recursion is now a design target.
Complex is 888/936 listed files; Escape is cached `model_schema`, not its separate
`verify_schema`; Custom is absent. ExtractBench counts five schema templates,
not individual extraction tasks or documents.
