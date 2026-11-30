# Provisional feature-oriented extraction60

**PROVISIONAL; NOT READY FOR FINAL GPU EVALUATION.** All60 unchanged upstream tasks
now have source-reviewed rubrics and compile on the fixed local snapshot. Seven
policy-rejected candidates were replaced before model evaluation and preserved in
`policy_negative_controls.json`; this intentionally changes the positive-suite
coverage and is not an equivalent-family substitution. No model output or measured
latency affected selection. Runtime preparation/linking and semantic scorer execution
remain separate gates.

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

Reference-path presence: patterns21, patternProperties4, static local refs18,
conditionals2, uniqueness3, numeric multiples3, anyOf7, oneOf12, allOf1, array
bounds21(min)/8(max), object bounds2(min)/1(max). Counts overlap. See coverage.json.

Sixty source-reviewed cases compile on the fixed snapshot; only20 selected
mutations have been independently checked. This is not runtime or full-feature
coverage. Missing: dependentRequired, contains/minContains/maxContains,
propertyNames, prefixItems, proven recursive-ref activation, and evaluated closures.

## Source sufficiency audit

See READINESS.md for current60/60 rubric status and source_dispositions.json for
explicit defects/ambiguities. The rubric retains original-reference values while
separately identifying source-corrected expectations. Two o60312 reference fields
are unscorable, rather than being invented source facts. Upstream inputs, schemas
and references are unchanged. Rubric specifications still need an executable
scorer and runtime preparation/linking checks before final evaluation.

The literal source audit is only triage: booleans, percentages, semantic aliases,
unknown values and inferred relationships require source review. Embedded schema
snippets were excluded from evidence searching, never stripped from model inputs.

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
