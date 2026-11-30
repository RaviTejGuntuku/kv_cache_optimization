# New60 extraction workload inventory

Inventory date: 2026-11-29. This is an acquisition/coverage audit, **not a frozen
60-task manifest and not evidence of compiler acceptance or baseline failures**.
No model outcomes were used to rank candidates. No schemas, prompts or narratives
were authored or altered for this inventory.

## Conclusion

There are enough upstream description-grounded tasks to select 60 without inventing
tasks. There is **not yet evidence of 60 upstream tasks covering every supported
feature**. The principal missing families are `dependentRequired`, active
`contains`/`minContains`/`maxContains`, and several closure/recursion interactions.
A larger pool solves task scarcity, not feature scarcity.

The useful new pool is **Benchson create/train: 1,000 existing upstream tasks**.
Its 394 schemas declaring Draft 2020-12 or no dialect are all new IDs relative to
old60; 388 passed schema checking and reference validation under 2020-12. Six had
unresolved-reference errors. This is not a compiler-coverage count or a full semantic
rubric audit. It is an upstream *training* split: use as development-exposed material,
not an unseen generalization test. Do not hide that distinction in the paper.

## Pinned sources and reproducibility

| Source | Exact snapshot / location | License and use |
|---|---|---|
| Benchson create/test, 150 records | [revision 7962b0947f7d96eb3a0e6b9b928d939c7f3061a6](https://huggingface.co/datasets/aviv1ron1/Benchson/tree/7962b0947f7d96eb3a0e6b9b928d939c7f3061a6/create); local `experiments/specs/targeted_semantic60/benchson-create-test.jsonl.gz` | Dataset card: MIT; record source/subset and original schema provenance too. Existing old60 uses 14 records. |
| Benchson create/train, 1,000 records | [original JSONL](https://huggingface.co/datasets/aviv1ron1/Benchson/resolve/7962b0947f7d96eb3a0e6b9b928d939c7f3061a6/create/train.jsonl) | Same pinned revision/card. Each row supplies `name`, `description`, `schema`, `reference_json`, `source`, `subset`. Retrieved unchanged for this audit. |
| mdonigian, 500 records | [revision 0435570007cd6f06b2775021d23d8547e2eb6e3a](https://huggingface.co/datasets/mdonigian/json-schema-compliance-benchmark/resolve/0435570007cd6f06b2775021d23d8547e2eb6e3a/json_schema_compliance.jsonl); local `experiments/specs/targeted_semantic60/mdonigian.jsonl.gz` | Dataset card: Apache-2.0. Existing old60 uses 46 records. Synthetic niche-domain benchmark; upstream provenance does not mean real collected field observations. |
| LLM Structured Output Benchmark | [repository revision ecbc4388239e03666a34cb6b4fda35a87254f187](https://github.com/hejunjiecao/llm-structured-output-benchmark/tree/ecbc4388239e03666a34cb6b4fda35a87254f187) | MIT. `data/extraction_cases.jsonl`: 48 source-bearing order-support cases, one explicit2020-12 schema. Useful simple controls, not complex-feature coverage. |

Identity checks below use old60's `upstream_id` from
`experiments/specs/targeted_semantic60/tasks.json`, not titles or output similarity.
Final selection must also deduplicate schemas/source descriptions across revisions.
Preserve complete source files, SHA256 hashes, original IDs and attribution in the
frozen manifest. Reference answers belong only in scoring, never model inputs.

## What the existing pools actually cover

Counts below are **schema keyword presence**, not activated-feature counts. The
walker visits schema-bearing maps/lists and follows no external references; it does
not count arbitrary JSON instance keys named `if`. Definitions are counted even
when unused. Consequently these are upper bounds on extraction feature coverage.

| Feature | mdonigian extraction-style109 | Benchson test150 | Benchson train1000 | Train declaring2020-12 or no dialect394 |
|---|---:|---:|---:|---:|
| `if` | 18 | 1 | 19 | 0 |
| `dependentRequired` | 0 | 0 | 0 | 0 |
| `dependentSchemas` | 0 | 0 | 0 | 0 |
| `contains` | 0 | 0 | 3 | 0 |
| `minContains` / `maxContains` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `uniqueItems` | 11 | 9 | 69 | 0 |
| `propertyNames` | 0 | 2 | 15 | 0 |
| `patternProperties` | 0 | 15 | 95 | 10 |

The full mdonigian500 still has zero `dependentRequired`, `dependentSchemas`,
`minContains`, or `maxContains`. Four rows contain `contains`: eval-239/242/246
(minimal witness prompts) and eval-301 (contextual, asks for realistic invented
measurements). None establishes a source-grounded matching-count extraction case.

Benchson train dialect census: 385 unversioned, 9 Draft2020-12, 366 Draft04,
228 Draft07, 10 Draft06, 2 Draft2019-09. Test: 60 unversioned, 62 Draft04,
27 Draft07, 1 Draft06. The current no-legacy-adapter policy must not be evaded by
removing `$schema`. Potentially equivalent old-dialect schemas require a separate,
explicit compatibility decision and preserved original provenance.

## Feature matrix tied to the actual implementation

Source of this inventory: `implementation/compiler/plan.mli`, `lower.ml`, the
compiler/runtime tests and `docs/optimization/SUPPORT.md`. A plan constructor is
not a claim that every schema using its corresponding keyword is supported.

| Feature family | Actual IR / work to exercise | Candidate evidence and remaining hole |
|---|---|---|
| Primitive/enum/constant/null values | `Finite`, `Literal_choices`, `Integer_choices`, `Number_value` | New order cases EXT-001/009/010; mdonigian eval-063; Benchson controls. |
| Exact numeric bounds and multiples | `Numeric_value` | eval-342, eval-392, eval-402 activate decimal constraints; use exact decimal scoring. |
| String bounds and regular patterns | `String_value`, `Regular_string` | eval-063/285/392/402; EXT-001. Distinguish simple DFA patterns from unsupported regex constructs. |
| Declared/open/closed objects | `Object`, `Object_merge` | eval-285/392; Benchson o39256. Required, optional and forbidden extras need separate contrasts. |
| Key languages and object cardinality | `Dictionary`, `Counted_object` | o39256, o61781, o83838, sp_310_Normalized; o89496 cardinality candidate. Active `propertyNames` still missing in policy-compatible source tasks. |
| Positive field dependencies | `Object.slot.requires` (`dependentRequired`) | No qualifying upstream task found. Legacy `dependencies` is not automatically equivalent or admissible. |
| Conditionals and field exclusions | `Dispatch`, continuation objects | New eval-285 (same-controller nested conditional), eval-291 (required field plus tightened numeric bound). New support must pass production compilation, not just reduced fixtures. |
| Branch alternatives | `Union` / proven partitions | Benchson o55657/o61781/o83838, with composition/proof checks pending. Preserve every feasible branch; do not rewrite to the reference branch. |
| Homogeneous arrays and tuples | `Array`, `Tuple` | eval-342/392/402; o4253/o43084. Genuine `prefixItems` extraction remains unverified; legacy `items: [...]` is excluded. |
| Whole-item uniqueness | `Unique_array`, `Distinct_array` | eval-342 strings, eval-392 closed records, eval-402 nested string arrays. This does not test uniqueness-by-ID, which is not standard `uniqueItems`. |
| Matching counts / uniqueness interaction | `Matching_array`, `Partitioned_array`, `Distinct_matching` | No qualifying active extraction task found; 3 Benchson train keyword hits are insufficient (see below). |
| Static local references and recursive structure | `Call`, referenced lowering | o55657/o83838 have local references; recursion activation and a source-grounded bounded recursive result still need verification. |
| Static evaluated-property/item closure | Normalized object/array construction | No qualifying active extraction candidate established. Do not count an unused declaration. |
| Annotations/formats | Prompt metadata / configured format behavior | Descriptions present broadly; date/time values in eval-392/402. Do not label annotations as assertions or claim all `format` values are enforced. |
| Unrestricted JSON fallback | `Any_json` | Must distinguish an open-value control from a feature-enforcement success. It cannot establish rich-schema coverage. |

## Actionable new candidates

All IDs in this table are absent from old60. They are candidates, **not promises of
compiler acceptance**. Benchson train references listed below passed Draft2020-12
schema/reference validation without format assertions. mdonigian references were
checked with exact decimal parsing to avoid floating remainder artifacts.

| Upstream ID | Source-supported task / constraint activation | Separating mutation to validate before freezing |
|---|---|---|
| md eval-063 | Vintage radio inspection: mast45.2m, frequency145MHz and source-listed inspection measurements; scalar bounds/patterns and uniqueness. | Duplicate an element in the source-listed unique array; independently verify path and violation. |
| md eval-285 | Aquarium report explicitly says marine, salinity35 and Na:Cl1.16. Marine branch requires `salinity_psu` and `ionic_ratio`; nested freshwater alternative remains in schema. | Delete `ionic_ratio` while preserving marine. Contrast is invalid even though common required fields remain. |
| md eval-291 | Washed-rind cheese, humidity82.5%, 120days, supplied wash solution. Branch requires wash solution and humidity>=75. | Remove `wash_solution`; separately change humidity to74 (allowed by base0..100 but forbidden in washed branch). |
| md eval-342 | Seed accession with germination87.5%, moisture6.2%, three named unique viability dates. `multipleOf:0.1`, unique strings and array bounds. | Change87.5 to87.55; duplicate one date. Validate mutations independently. |
| md eval-392 | Three timed GPS samples and two mushroom clusters from paragraph. Exact closed-record uniqueness and numeric bounds. | Duplicate an entire GPS record; changing only a timestamp is not a duplicate and must remain allowed if otherwise valid. |
| md eval-402 | Forestry plan37.50hectares, operational windows and source-listed machines/adjacent parcels. Decimal multiples and unique string collections nested in records. | Duplicate an allowed-machine entry within one window; change area to37.505. |
| md eval-405 | FT8 radio contact,14000kHz, supplied antenna/propagation and auxiliary contacts. Optional unique record collection. | Duplicate an auxiliary contact only if source actually includes that collection; otherwise do not claim uniqueness activation. |
| Benchson train o39256 | Chatbot configuration with two named connection strategies and required `jid`/`password_env` values under dynamic keys. `patternProperties: {".*": object-schema}`. | Remove `jid` from one strategy. This tests value rules for dynamic keys, not a restrictive key alphabet. |
| Benchson train o61781 | Four social accounts and source-defined board configuration; Twitter credential keys match one disjoint regex, values minLength3. | Replace a populated Twitter credential with a two-character string. Check the original source/reference includes the chosen key. |
| Benchson train o83838 | Compose web/database/network/volume configuration with localrefs and typed dynamic maps. | Replace source-specified service with a nonobject value; trace to original property-pattern and ref. More complex branch support needs audit. |
| Benchson train o55657 | Docker service settings, source-specified resources/environment/ulimits; localrefs and array-versus-map alternatives. | Change populated ulimit to a string; original branch permits integer or the required soft/hard object. |
| Benchson train sp_310_Normalized | Recovery workflow with source-described email correction and named operations; dynamic `^iglu:` keys and minimum one property. | Empty the root object to violate minProperties1; independently check operation-specific type constraints. |
| Benchson train o89496 | Source-described Airflow DAG, timeout/access configuration and localrefs. Extra-link items specify exactly one property. | Only claim min/maxProperties if reference/source includes extra links; add a second key to such an item. |
| Benchson train o34342 | Explicit2020-12 document-viewer settings, modules, locales, source labels. | Delete a genuinely required source field; detailed path rubric pending. Useful large structured control, not conditionals coverage. |
| Benchson train o4253 / o43084 | Explicit2020-12 achievement levels/rewards and assembly assets/bounding boxes, respectively. | Remove required nested fields / violate actual item bounds; exact paths pending. |
| order EXT-001 / EXT-009 / EXT-010 | Source refund49.99EUR; missing order number; missing order/amount/currency. Strict2020-12 schema, nullability, pattern and finite labels. | Invalid order ID `bad`; currency `JPY`; negative amount; missing required null-bearing field. Useful uncertainty controls, not rich-schema padding. |

Mutation rows are proposed coverage checks, not completed mutation-test results.
The parent source, schema and source-based score rubric must be reviewed together;
a stored reference passing validation does not prove every value is in the source.

## Tempting candidates that must not be misrepresented

- md eval-353 has array-valued `items`, fails the2020-12 metaschema. Do not silently
  convert it to `prefixItems` to gain tuple coverage.
- md eval-032 (direct), eval-401 (minimal), eval-239/242/246 (minimal) ask for a
  witness. Their reference documents are not source evidence.
- md eval-301 asks for realistic invented bloom measurements; it is not extraction.
  Its `contains` predicate also omits `required` for chlorophyll, so a sample without
  that property can match. Do not describe it as guaranteeing an observed value>=10.
- md eval-323 mentions observed spores but supplies no numeric count. Comparing its
  generated count against the stored15000 as a factual answer would be unjustified.
- Benchson train utam-page-object and utam-page-object-2.2.0 have `contains` only in
  a profile-definition array. Their supplied login-page references do not establish
  active profile matching. Both declare Draft07.
- Benchson train workflows has `contains` in auth scope alternatives. The visible
  workflow source/reference does not establish those scopes are requested; Draft07.
- Benchson propertyNames candidates sourcehut-build-0.65.0, pnpm-workspace, and test
  staticwebapp.config/bxci.schema-1.0.1 are promising *legacy-declared* tasks, not
  automatically admitted2020-12 tasks. pnpm activates dependency-name lengths;
  sourcehut names install/build tasks under a key regex.
- JSON Schema Test Suite, SchemaBench and JSONSchemaBench schema-only fixtures
  help CPU conformance coverage; they cannot supply missing extraction source text.

## Additional upstream search

| Primary source | What was inspected / disposition |
|---|---|
| [ContextualAI/extract-bench](https://github.com/ContextualAI/extract-bench/tree/ca817638852a23bb17ca9aaeb82ccdd29e9af9ca) | Repository tree: five schema templates and PDF+gold folders (research,10kq,credit agreements,resumes,swimming). User previously removed PDF tasks. Not admitted without a fixed text normalization policy and source review. No claim these cover missing dependencies/matching counts. |
| [run-llama/ExtractBench](https://github.com/run-llama/ExtractBench/tree/8167af18904f2d4363c5e0a927cdaa5a472cc986) | Distinct project with same name. Repository code inspected via tree; actual external dataset/schema inventory still pending. Do not merge its identity/results with ContextualAI's benchmark. |
| [Structured Output Benchmark paper](https://arxiv.org/html/2604.25359v1) | Describes text-normalized QA/document/transcript tasks. Actual release records/license/schema keyword coverage not verified in this audit; not counted toward60. Potential longer-context acquisition lead. |
| [hejunjiecao benchmark](https://github.com/hejunjiecao/llm-structured-output-benchmark/tree/ecbc4388239e03666a34cb6b4fda35a87254f187) | Downloaded and inspected48 extraction rows, explicit2020-12 schema and MIT license. All share a simple four-field schema: no dependencies/conditionals/contains. Select a few controls only. |

## Next selection procedure

1. Preserve old60 unchanged. Start with the388 reference-valid Benchson train
   candidates plus new source-bearing mdonigian records and a few order controls.
2. Run original schemas through the production compiler and artifact preparation;
   record all rejects without removing them to improve reported coverage. Acceptance
   alone is not extraction success. Do not use prior baseline wins as a selector.
3. Build schema-location and instance-path coverage for actual executed branches,
   localrefs and source-required fields. Independently validate separating mutations.
4. Freeze60 IDs/source/schema hashes and source-grounded rubrics BEFORE new model
   measurements. Keep duplicate-domain controls limited; label train/development use.
5. Report uncovered feature rows explicitly. Before claiming full feature coverage,
   continue acquisition or obtain permission for a separately labeled adapted
   extraction supplement. No fabricated narrative has been added by this audit.

## Provisional60 package (follow-up)

`experiments/specs/feature_extraction60_candidate/` now contains60 provisional
upstream tasks:40 Benchson create/train,12 mdonigian extraction-style,4
LlmStructBench2 business-email tasks and4 SOB source-grounded structured-QA
controls. The QA controls are not mislabeled as document transcription. All60 IDs
and canonical schema hashes are distinct from old60. The bundle retains exact
original records, schemas, references, prompts/source inputs, revisions and hashes.

`build.py` chooses by reference-instantiated feature coverage and source-family
diversity, never measured wins or compiler acceptance. `validate.py` checks original
input preservation, identity/hash disjointness and independent reference validity.
Neither establishes source sufficiency or production compiler acceptance. The
manifest is explicitly PROVISIONAL_NOT_FROZEN; no GPU evaluation was performed.

Follow-up source audit expanded the evidence:

- [SOB text test](https://huggingface.co/datasets/interfaze-ai/sob/tree/c118e38abdef6a8e1beba183405c70b28ff7d5a8): all5000 schemas downloaded/inspected;
  zero dependentRequired, contains/minContains/maxContains, if, oneOf/anyOf/allOf,
  pattern, uniqueItems, propertyNames, patternProperties or refs.13 minItems and12
  maxItems. MIT benchmark, underlying HotpotQA CC-BY-SA-4.0.
- [LlmStructBench2](https://huggingface.co/datasets/HTW-KI-Werkstatt/LlmStructBench2/tree/888c33f8dd94e0c503399fd478a763c772ca0d6a):8 explicit2020-12 email schemas;
  patterns but no dependency/conditional/matching-count/uniqueness keywords.
  CC-BY-4.0. Original email source and ground truth are provided separately.
- [LlamaIndex ExtractBench](https://huggingface.co/datasets/llamaindex/ExtractBench/tree/cf8568882e56774bc550a58e054d88620176eb27): downloaded all370 environment
  schemas with no errors,70 distinct canonical schemas. Zero dependentRequired,
  contains/minContains/maxContains, if, oneOf, allOf, pattern, uniqueItems,
  propertyNames or patternProperties;263 anyOf and290 ref-containing schemas.
  Apache-2.0 dataset card. PDF documents were not imported.

The provisional package has real coverage holes, particularly dependencies and
matching counts. It must not be described as feature-complete. The source audit
also excluded Benchson o89629 (wifi described enabled, referencefalse) and o20272
(conflicting bulk-disable instructions). It flags o33426 for underdetermined flags.
Literal source occurrence is only a review lead; embedded schemas are excluded
from evidence searches, and boolean/arithmetic/paraphrase inferences need review.

### CPU readiness follow-up

The provisional package now has a fixed-binary production-profile compiler audit:
53/60 accepted,7 rejected,27.479seconds total local compiler wall time, no timeout.
Raw outputs and SHA256 fingerprint are retained in the package. Six source rubrics
(67 leaf facts) and13 independent separating mutations are versioned; these six
all compile.54 rubrics and full artifact/link/runtime readiness remain unfinished.
See `experiments/specs/feature_extraction60_candidate/READINESS.md` for exact
profiles, all rejection diagnostics, semantic omission rules and remaining gaps.
No entire60 freeze, GPU evaluation or full-feature coverage claim is warranted.

Source-review batch2 brings the provisional suite to16 reviewed tasks/190 leaf
facts and20 independent mutation checks (11 schema-invalid,9 schema-valid factual
errors).14 reviewed tasks compile;2 remain source-ready/compiler-rejected, keeping
those categories separate.44 source rubrics remain. Active patternProperties value
constraints and object-cardinality examples now have source evidence. Custom
`$extends`/`_uniqueItems` and instance strings AT_LEAST_ONE/CAMEL_CASE are explicitly
not counted as standard reference/uniqueness/matching/key assertions.

Source-review batch3:24/60 tasks,291 per-field evidence rubrics, including all12
mdonigian candidates.22 reviewed tasks compile;2 still reject.36 source rubrics
remain. Missing/unknown source facts, equivalent timestamps, number normalization
and free-text summaries now have explicit semantic rules independent of schema
validity. No original task or reference was modified.

Source-review batch4:29 reviewed/336 leaf facts. Replaced source-ambiguous Benchson
o33426 with original o39256, and SOB000bbd8 with original SOB002ce826. The latter
avoids inventing an unstated run-end-year clipping convention. Current suite stays
60; original and replacement provenance retained, no original60 changes. Both
replacement schemas compile on the same hashed snapshot: still53/60 overall.
27 source-reviewed cases compile,2 reject;31 source rubrics remain. All4 current
SOB controls reviewed, including allowance for additional correct source facts
beyond the stored reference. Full-feature and full-readiness claims remain unwarranted.

Source-review batch5:33 reviewed tasks/398leaf facts, covering all12 mdonigian,
all4 current SOB andall4 current business-email tasks.27 Benchson rubrics remain.
Invoice000 was replaced by original shift_swap000 due to an unsupported overdue
chronology/base_date; removed source and exact rationale retained. Recipient-name
inferences, unknown values and first-person resolution have explicit alternatives.
31 reviewed tasks compile;2 reject. Current whole60 compiler result stays53/7.

## Current candidate readiness checkpoint

All60 current candidates now have source-reviewed rubrics:1,437 field/container
records, including15 explicit empty containers and2 explicitly unscorable
source-unsupported reference fields. Seven compiler-policy exclusions were replaced
by unmodified upstream tasks before model evaluation; originals/diagnostics remain
in `feature_extraction60_candidate/policy_negative_controls.json`. Mapping, before/
after feature counts and source dispositions are explicit. No model wins informed
selection and original60 remains unchanged.

Current fixed-snapshot acceptance is60/60 (compiler SHA25667354d127b304bbdb0aeca6ee6db7965e7ab3750698c502b872f6c850d308dac),
not an end-to-end claim. Twenty independent mutation classifications pass. Sources
sp310/kb112 contain reference escaping defects; rubric expectations follow source,
original references preserved. o60312 has2 unsupported Mesos booleans, unscored.

Coverage is not equivalent after substitution: active not4→0, allOf2→1, anyOf9→7,
patternProperties8→4. No matching/dependency-count source gap was filled. Full-source
review is complete, but production preparation/linking, executable semantic scoring,
and final freeze remain. Read the current READINESS.md rather than historical
incremental counts above.
