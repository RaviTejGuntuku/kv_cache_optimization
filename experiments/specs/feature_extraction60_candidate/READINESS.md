# Candidate60 readiness: fixed local compiler + reviewed source subset

## Concrete status

| Gate | Count | Meaning |
|---|---:|---|
| Original inputs/schemas and provenance retained |60/60| All IDs and schema hashes distinct from old60 |
| Independent original-schema reference validation |60/60| Exact decimal multiples; format annotations are not asserted |
| Production-profile compiler accepted |53/60| Compilation only; not tokenizer linking or end-to-end generation |
| Compiler rejected |7/60| All retained and reported below, no task replacement to conceal rejects |
| Reviewed per-field source rubrics |33/60|398 leaf facts;31 compile,2 have separately recorded compiler rejections |
| Original-schema separating mutation checks |20|11 schema-invalid +9 schema-valid but factually wrong instances |
| Full60 ready/frozen |No|27 source rubrics remain; production preparation/linking also remains |

## Fixed compiler evidence

Binary SHA256:
`67354d127b304bbdb0aeca6ee6db7965e7ab3750698c502b872f6c850d308dac`.
The existing built executable was copied before any invocation; no Dune build or
implementation edit occurred. All60 original schemas compiled sequentially with
no timeout. Total compiler wall time:27.479s on the local Mac (not a GPU timing claim).

Mode=`schema`, numeric significant_digits16/orders[-12,12]. Execution defaults
lowered into the plan match the current pilot: value4096bytes, items16,
properties16, key128bytes, recursive_calls128. These are execution policies,
not compile-time resource rejection thresholds. Pilot max_json_depth3 is not a
compiler CLI parameter and is not verified here; preparation must still check it.
No tokenizer linking, model call or runtime generation was performed.

`compiler_acceptance.json` records every outcome, duration, schema hash and output
size. `compiler_outputs.tar.gz` preserves all60 raw compiler outputs; its hash is
recorded in the report. `compile_audit.py` reproduces the procedure using a copied
current executable, producing a new explicitly fingerprinted report.

| Rejected upstream ID | Diagnostic | Interpretation pending structural audit |
|---|---|---|
| o36016 | UNSUPPORTED_COMBINATION at definitions/fields | oneOf lacks supported exclusive partition |
| o60770 | CONSTRUCTION_UNAVAILABLE, root | Joint field exclusion |
| o69430 | CONSTRUCTION_UNAVAILABLE, root | Joint field exclusion |
| o77367 | CONSTRUCTION_UNAVAILABLE, root | Joint field exclusion |
| o55657 | UNSUPPORTED_COMBINATION at constraints/anyOf/1/not | Same-instance applicator composition |
| o69319 | UNSUPPORTED_DIALECT at tArrayRef/items | Embedded legacy dialect despite unversioned root |
| calculate_area_69d66e10 | CONSTRUCTION_UNAVAILABLE, root | Applicator sibling intersection |

The current support policy permits independently constructible conditional trees
and isolated positive at-least-one presence groups; it excludes coupled controller/
exclusion/property-count presence groups. These seven diagnostics are not all
assumed intentional exclusions: rule-level classification still needs inspection.
Historical M287 and T20 remain intentional rejections; neither was added to new60.

## Reviewed and versioned six-task rubric slice

`reviewed_rubrics.json` freezes source evidence and comparisons for:

- Benchson o39085:4 explicit configuration facts.
- Benchson o44298:6 media options; source75% means0.75, and source autoResume=true
  overrides the schema's annotation default=false.
- mdonigian eval-285:11 aquarium facts, including the activated marine conditional.
- mdonigian eval-291:14 cheese facts, including washed-rind numeric tightening.
- mdonigian eval-342:8 seed facts, unique dates and exact decimal measurements.
- mdonigian eval-392:24 fungal survey facts, whole GPS record uniqueness.

Each leaf has an expected value, checked quotation from the original source,
comparison rule and request-level omission rule. Numeric equality is by value,
not string serialization. Natural-language odor descriptions permit meaning-
preserving variants. Collections are matched by their source identifiers where
appropriate; dates may be reordered but the GPS temporal sequence is meaningful.

Semantic correctness remains independent of schema validity. Eval-291 specifically
asks for required fields: omitted optional source facts reduce reported recall,
but do not alone fail that request; incorrect optional facts *if emitted* do fail.
Unknown additional assertions need source review rather than automatic acceptance.
This distinction is part of the frozen rubric, not a post-result score adjustment.

`mutation_checks.json` stores full changed instances and independent validation
errors. These are CPU diagnostic mutations, **not authored extraction tasks**:

| Feature | Invalid contrast | Valid-schema factual-error contrast |
|---|---|---|
| Constant | Wrong tool literal | Wrong output file path |
| Numeric bound | volume1.1 | volume0.5 instead of source0.75 |
| Conditional required field | Marine without ionic_ratio | salinity34 instead of35 |
| Conditional tightened value | Washed humidity74 | humidity80 instead of82.5 |
| Exact multiple | germination87.55 | germination87.6 instead of87.5 |
| Unique strings | Repeated viability date | — |
| Unique records | Duplicated entire GPS observation | pH6.6 instead of6.5 |

All13 checks pass their expected schema classifications. None claims the engine or
baseline emitted these documents. No upstream schema/input/reference was changed.

## Remaining blockers, precisely

1.27 per-field source rubrics are unreviewed. Source-defective o33426 and SOB000bbd8 were replaced before freezing; originals are retained for audit.
2.7 original schemas reject; distinguish deliberate shape exclusions from missing
  constructors before deciding task eligibility. No replacements based on wins.
3.53 compilation successes still need artifact preparation/tokenizer linking and
  reference feasibility under the full runtime policy, including depth3.
4.Missing actual extraction coverage remains: dependentRequired, contains,
  minContains, maxContains, propertyNames, prefixItems, active recursive refs and
  evaluated closure. Existing source searches do not justify claiming these covered.
5.Mutation evidence covers selected reviewed tasks, not all60 or every
  branch. Preserve these distinctions in any website or experiment launch.

## Source review batch2

Ten additional unchanged upstream tasks now have per-field evidence: o72111,
o28210, o48546, o39137, o83357, o69319, calculate_area_69d66e10,
kb_529_Normalized, sp_353_Normalized and o61781. Total16 tasks/190 leaf facts.
The last two add active dynamic-key value constraints and object-cardinality
coverage. o69319 and calculate_area_69d66e10 remain compiler rejections; source
readiness does not change their compiler outcome.

Seven additional independent mutations cover a dynamic-key value's minLength,
maxProperties on enrichment inputs, mixing two exclusive closed object shapes,
and the array alternative's minItems, plus three schema-valid factual errors.
Total20 checks:11 invalid-schema and9 schema-valid/semantic-invalid.

Interpretation notes:

- o61781 has `$extends` and `_uniqueItems` custom keywords; these are not standard
  `$ref`/`uniqueItems` assertions. The coverage claim is only its actual
  patternProperties value constraints. Its prose post-content label is scored
  by meaning, and Unicode date-format hyphens are normalized explicitly.
- sp_353_Normalized's expectedRows=AT_LEAST_ONE and propertyNames=CAMEL_CASE
  are **instance strings**, not contains/minContains/propertyNames assertions.
  Actual object cardinality constraints apply to the input configuration objects.
- Algorithm name AES-128-CTR is normalized to the original schema enum spelling
  aes-128-ctr; no cipher computation or invented data is needed.
- API credentials in these upstream synthetic tasks are benchmark values and
  retained unchanged. No external service is contacted.

## Source review batch3

All12 mdonigian tasks now have source rubrics. Eight newly reviewed records
(eval058/192/460/098/063/194/120/452) bring totals to24tasks/291leaf facts;22
compile and2 remain compiler-rejected.36 source rubrics remain.

The rubric explicitly handles missing measurements: third-hive mite load, second
flight altitude, second material expiry, and marine hardness/alkalinity cannot be
invented. Unknown/null versus omission is assessed semantically independently from
schema allowance. Numeric thousands separators, written twelve, and equivalent
timestamps are normalized; summary prose is evaluated against the source rather
than exact reference wording. eval194's germination notes have a source-faithful
summary rule, including the original regeneration threshold below60%.

## Source review batch4 and two replacements

The provisional suite remains exactly60 unmodified upstream tasks. Source audit
replaced o33426 with Benchson o39256 (explicit dynamic-key connection strategies),
and SOB000bbd8 with SOB002ce826 (explicit shopping-area comparison). Neither
replacement used model outcomes. Removed records and precise source conflicts are
retained in replaced_source_records.json/source_dispositions.json; original60 is
unchanged. source_replacements.json records the mapping.

All4 current SOB controls now have reviewed source rubrics. Total29tasks/336leaf
facts,27 compiler-accepted and2 compiler-rejected;31 rubrics remain. The shopping
comparison accepts both source destinations if emitted, despite a reference listing
only the winner. This avoids penalizing additional correct source facts.

Both replacement schemas compiled using the SAME hashed snapshot and policy; the
current total remains53accepted/7rejected. compiler_acceptance.json retains2
superseded observations, and the raw archive retains62 outputs. Current summed
compile time27.985s combines58 original observations plus2 source-replacement
observations; it is not a newly repeated60-task timing sweep.

## Source review batch5: business emails

All4 current business-email tasks now have reviewed rubrics. The invoice000 task
was replaced with unchanged shift_swap000-long-clean: invoice source calls a fee
due20July already due while the reference marks another invoice due5July not
overdue, without supplying the base_date required by the schema annotation. No
clock or chronology was invented to reconcile it. The removed record is retained.

Totals33tasks/398leaf facts;31 source-reviewed tasks compile and2 reject.27 source
rubrics remain (all Benchson candidates). Full corpus still53accepted/7rejected.
Shift replacement compiled using the same snapshot; raw archive now holds63
outputs, including3 superseded source cases. Times in compiler_acceptance.json
combine57 original observations and3 replacement observations, not a new sweep.

Recipient surnames inferred only from email local-parts are not mandatory semantic
answers: explicit greeting first names are accepted. Unknown named recipients may
be null; an explicitly addressed team is also source-faithful. Visitor escort name
is resolved from first-person statement plus signature, and request decisionStatus
is unknown because no decision is supplied. These are recorded per-field rather
than blindly accepting the reference as evidence.
