# Feature-coverage 60: externally sourced extraction stress suite

**60 unchanged upstream tasks; 30 verified XGrammar contrasts.** This is a deliberately
feature-focused development suite, not a random estimate of real-world traffic.
No model outputs or latency wins were used for selection.

| Selected group | Tasks | What the evidence establishes |
|---|---:|---|
| XGrammar rejects, our compiler accepts | **2** | Integer-bound conversion limitations in XGrammar 0.2.8 |
| XGrammar accepts an independently invalid document, our native probe cannot reproduce it | **28** | Enforcement gaps, not compilation rejection |
| Shared-coverage controls | **30** | Diverse schema shapes; no verified XGrammar gap claimed |
| Total | **60** | 37 mdonigian extraction, 20 Benchson create/train, 3 Benchson create/test |

The complete inspected source pool had **556 qualifying tasks: 554 XGrammar accepts,
2 rejects**. Thus a large genuine-rejection stratum is unavailable in this pool.
Relabeling ignored constraints as compiler rejections would be incorrect.

## What is ready

- 60/60 compile, prepare with the actual pinned Qwen3-8B tokenizer, and start both
 native interfaces under the production 4096-byte value policy.
- 59 original reference instances reproduce through the native generator with a
 scripted fixture provider. One 19-digit Twitter ID needs its **schema-permitted
 string representation** under our fixed 16-significant-digit numeric profile.
 That alternative is independently valid and reachable; the original numeric
 reference is retained, and numeric 19-digit support is **not** claimed.
- All 28 admitted-invalid diagnostics are blocked/unreachable in corresponding native
 fixture probes. 13 receive native value rejection; 15 cannot be supplied by the
 fixture provider because the runtime requires missing conditional fields or
 incompatible choices. These are reachability checks, not a universal proof.
- All 60 now have an executable semantic adapter in
 `implementation/feature_coverage60_scoring.py`: 26 identity-checked aliases to the
 unchanged original scorer, 28 detailed source-reviewed rubrics, and 6 additional
 source reviews. All 60 original references pass CPU rubric checks; source-fact
 mutations fail. This is scorer validation, **not model semantic accuracy**.
- The adapter checks original schema/input/reference identity, then scores factual
 content independently of schema conformance. It supports reviewed keyed-record
 matching, exact decimal values, timezone equivalence, known-unknown fields,
 embedded JSON formatting, source-specific typography, HTTP framing and the
 source-equivalent 19-digit string identifier. Arbitrary paraphrases or additional
 claims remain `unscored` for review; they are never automatic passes.
- Source-reviewed unordered sets assess membership; repeated copies of the same
 fact can preserve semantic membership while separately failing `uniqueItems`.
 Ordered measurements and GPS traces retain order; machine windows retain the
 correct dates-to-machine relationship. These are distinct correctness measures.
- **Runner integration remains explicit:** call
 `implementation.feature_coverage60_scoring.score(task, parsed_value)` for this
 candidate suite. The old runner is not changed by this adapter. The frozen
 `tasks.json`/HTML readiness labels describe the earlier CPU snapshot and are
 retained unchanged; this README records the later scoring milestone.

No GPU inference was run for this suite. Compilation/startup/reference reachability
are not empirical semantic accuracy, completion rate, or latency superiority.

## Actual distinguishing features

Task counts overlap:

| Independently demonstrated XGrammar gap | Tasks |
|---|---:|
| Conditional required fields |14|
| Scalar item uniqueness |7|
| Closed-record whole-item uniqueness |2|
| Exact decimal `multipleOf` |8|
| Pattern plus length intersection |1|

The shared controls also exercise static references, disjoint alternatives, nested
records, typed dictionaries, key patterns, cardinality, strings and numeric bounds.
The full activation matrix is in [TASK_INDEX.md](TASK_INDEX.md). Keyword presence
alone is never labeled an enforcement failure.

**Still missing qualifying source tasks:** dependentRequired, contains/minContains/
maxContains, propertyNames, prefixItems, evaluated closures and active recursive
references. This suite does not test the entire supported subset. A separately
labeled conformance annex can cover those families; do not invent extraction
narratives or alter upstream schemas without explicit agreement.

## Inspect and reproduce

- [tasks.json](tasks.json): authoritative selection, original input/schema/reference,
  source records, pinned URLs/hashes, diagnostics and source review.
- [TASK_INDEX.md](TASK_INDEX.md): one row and a separate JSON inspection file per task.
- [runtime_preflight.json](runtime_preflight.json): production preparation/native probes.
- [enforcement_probes.json](enforcement_probes.json): independent invalidity and
  XGrammar token-matcher admission **through EOS**.
- [source_review_additions.json](source_review_additions.json): six new source reviews.
- [preflight_exclusions.json](preflight_exclusions.json): o71528 capacity failure,
  replaced by unmodified mdonigian eval-140 before any model evaluation. Original result
  remains in runtime_preflight_initial.json; this is an implementation capacity
  failure, not an unsatisfiable schema or policy-level feature rejection.

```sh
.venv-structured-gen/bin/python -m experiments.specs.feature_coverage60_candidate.inventory
.venv-structured-gen/bin/python -m experiments.specs.feature_coverage60_candidate.compile_pool
.venv-structured-gen/bin/python -m experiments.specs.feature_coverage60_candidate.probe_gaps
.venv-structured-gen/bin/python -m experiments.specs.feature_coverage60_candidate.select
.venv-structured-gen/bin/python -m experiments.specs.feature_coverage60_candidate.validate
```

Inventory downloads pinned upstream snapshots; large intermediate source pool,
compiler artifacts and logs are local reproducible intermediates. Selected source
records and summary evidence are committed. Schemas declaring older dialects are
excluded under the current project policy; this is not a claim that all such schemas
would have different semantics. Format assertions are not enabled. Tests use exact
decimal multiple validation. CPU matcher vocabulary is 256 byte tokens plus EOS;
actual Qwen tokenizer preparation is measured separately.

Semantic adapter regression tests:

```sh
.venv-structured-gen/bin/python -m unittest implementation.tests.test_feature_coverage60_scoring -v
```

The adapter is a conservative source-fact checker, not an official upstream scorer
or a complete natural-language entailment judge. Frozen exact-output review
corrections from older model runs are not transferred to new answers.
