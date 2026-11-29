# Provisional feature-oriented extraction60

**NOT FROZEN; NOT READY FOR GPU EVALUATION.** These are60 unchanged upstream tasks
with valid reference documents, not60 proven-supported or fully source-audited tasks.
No baseline or ours output, measured latency, or compiler outcome affected selection.

- 40 Benchson create/train description-grounded configuration tasks.
- 12 mdonigian extraction-style tasks, including conditionals and uniqueness.
- 4 LlmStructBench2 business emails (one original long/clean source per scenario).
- 4 SOB text-grounded structured QA controls. These are explicitly QA, not document
  transcription; they exercise source interpretation and do not fill complex-feature gaps.

All60 IDs **and canonical schema hashes** are distinct from old60. Benchson training
split is development-exposed data, not held-out generalization evidence. Old60 is
unchanged. Exactly60 candidates does not imply comprehensive feature coverage.

## Files and reproduction

`tasks.json` is the authoritative provisional bundle: unchanged original record,
input/schema/reference, pinned provenance and hashes, instantiated constraint
locations, and per-field source triage. `coverage.json` is the compact feature index;
`TASK_INDEX.md` is the readable task list. `excluded.json` records source/dialect/
validation exclusions. No source reference is intended for the generation prompt.

From the repository root:

```sh
.venv-structured-gen/bin/python experiments/specs/feature_extraction60_candidate/build.py
.venv-structured-gen/bin/python experiments/specs/feature_extraction60_candidate/validate.py
```

The builder fetches pinned upstream bytes (temporary cache outside the repo), then
selects fixed source quotas. Within each quota it maximizes newly activated feature
kinds, diversifies upstream category/name families, prefers feature breadth, and
breaks ties by original ID. This is an engineering diagnostic cohort, not a random
sample representative of the source populations. Near-duplicate source families
remain visible and need review before freezing. No compiler acceptance filtering.

Original source descriptions/emails/prompts are retained verbatim. SOB's input
assembly is its original context plus two newlines plus original question; both
original fields remain available. No schema rewriting or fabricated narratives.
Validation uses Draft2020-12 with exact decimal `multipleOf` and no optional format
assertions. Thus it does not certify a format-assertion implementation profile.

## Coverage achieved and not achieved

Reference-path presence: patterns23, patternProperties8, static local refs19,
conditionals2, uniqueness3, numeric multiples4, anyOf9, oneOf11, allOf2, array
bounds24(min)/9(max), object bounds1(min)/1(max). Counts overlap.

These are instantiated constraints, **not independent mutation tests or successful
compiler executions**. Some alternatives may violate our supported composition
rules; keep those visible until production compilation and structural classification.

Missing: dependentRequired, contains/minContains/maxContains, active propertyNames,
2020-12 prefixItems, proven recursive-ref activation, evaluated-property/item closure.
No amount of simple controls makes those rows covered.

## Source sufficiency audit and known defects

The bundle stores per-leaf literal occurrences as audit leads, never semantic scores.
Embedded JSON schemas are removed from the *evidence search only* (12 md prompts),
so an enum/bound listed by the schema does not count as a source fact. The actual
model input is unchanged. Booleans, nulls, percent conversions, paraphrases and
inferred values need human/agent source reasoning even if no literal match exists.

Concrete manual checks:

- md eval-285: marine source explicitly supplies salinity35 and Na:Cl1.16; removing
  ionic_ratio is a useful conditional contrast. Full per-field rubric still pending.
- md eval-291: washed cheese/source humidity82.5 establishes its required wash
  solution and conditional humidity>=75. Full per-field rubric still pending.
- Benchson o44298: low literal-match rate is expected: prose defines four booleans
  and volume75%, while reference volume is0.75. This is not source insufficiency.
- Benchson o20272 was excluded: prose says bulk requests disabled but explicitly
  states nobulk=false, creating conflicting source instructions.
- Benchson o89629 was excluded: prose enables wifi, reference wifi=false.
- Benchson o33426 remains **review-needed**: source says some other features disabled;
  several specific flags in the reference may be underdetermined. Do not score those
  against the reference without an explicit source-based rubric, or replace task.
- SOB 001046c18f... has five inferred booleans: the supplied movie descriptions
  establish American/adventure/shipwreck/island-home criteria. Missing literal
  `true` tokens are expected, not hallucination evidence.

All records remain provisional_source_review_required. Required next gate: inspect
source/reference disagreements, freeze allowed inferences and per-field evidence,
run separating mutations and production compiler/artifact checks, then freeze the
suite. Do not launch final evaluations from this provisional bundle.

## Broader source search

In addition to Benchson1150 and mdonigian500:

- SOB's complete5000 text test records, revision
  `c118e38abdef6a8e1beba183405c70b28ff7d5a8`, have zero conditional, dependency,
  matching-count, uniqueness, key-pattern or composition keywords;13 have minItems,
  12 maxItems. Rich context does not imply expressive schemas.
- LlmStructBench2 revision `888c33f8dd94e0c503399fd478a763c772ca0d6a` has8 original
  explicit2020-12 business-email schemas; patterns, but none of the missing
  dependency/matching/conditional/uniqueness keywords. CC-BY-4.0.
- LlamaIndex ExtractBench revision `cf8568882e56774bc550a58e054d88620176eb27`:
  downloaded all370 task environment schemas (70 distinct canonical schemas),
  no download failures. Zero dependentRequired/contains/minContains/maxContains/
  if/oneOf/allOf/pattern/uniqueItems/propertyNames/patternProperties.263 contain
  anyOf,290 localref declarations. Source docs are PDFs; no tasks were imported.

These are checked acquisition gaps, not a theorem that no suitable tasks exist.
Search queries for extraction + dependentRequired/minContains did not expose a
qualifying primary-source task. Continue sourcing or obtain explicit permission for
separately labeled adaptations; do not silently extend upstream schemas.

Source audit update:29 tasks/336 leaf facts have reviewed rubrics. Two source-defective
candidates were replaced with unchanged upstream tasks, preserving60 and recording
provenance in source_replacements.json. See READINESS.md;31 rubrics remain, and the
whole suite is still provisional. Current compiler acceptance remains53/60.

Business-email source review: invoice000 replaced by unchanged shift_swap000 due
to contradictory/underspecified overdue chronology; see source_dispositions.json.
Current source review33/60 (398leaf facts);27remain. The full suite is not frozen.
