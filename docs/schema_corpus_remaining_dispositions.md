# Remaining corpus dispositions: independent schema review

Date: 2026-11-28. This is a read-only review of the saved schemas and results, not a new compiler run or a claim of end-to-end correctness. Compiler error codes are observations, not the classification oracle. All sources are interpreted under the project's effective Draft 2020-12 policy.

## Evidence and counting

Original audit: `experiments/results/20261128_schema_preserving_corpus/results.jsonl`, 2,386 rows, compiler SHA-256 `06d9a97e3ba0ce341bbb03e5521d247b666c581c9b2d52167a2d3dcc9163cfa4`. Case numbers below identify its `cases/<number>/schema.json` unambiguously; numeric task IDs alone do not identify a benchmark.

Recursion follow-up: `experiments/results/20261128_recursion_profile_followup/results.jsonl`, 23 selected rows, compiler SHA-256 `f6b1fe57932f304f168c7d3f6fd82df687f1213298dd6982a5c35a94522f6f17`. It records **18 compiled, 5 errors**. The 18 compiled rows contain **17 distinct schema hashes**: Kubernetes/kb_221_Normalized and Kubernetes/kb_222_Normalized are identical. These are replacement observations for selected existing corpus entries, **not 18 additional globally accepted schemas**. A global total requires joining by benchmark, ID and schema hash and replacing the original observations.

The separate acceptance review and executable regressions are in `schema_corpus_acceptance_review.md`. This document resolves the remaining rejection labels; it does not supersede those soundness checks.

## Five original candidate rejections

| Task (original case) | Concrete semantics | Disposition / MVP action |
|---|---|---|
| SchemaBench-Escape-local **536** (953) | `object` requires `id`; its two `oneOf` branches constrain optional `type` to string versus array-of-strings. `{"id":"x"}` matches both branches and fails `oneOf`; `{"id":"x","type":"t"}` and `{"id":"x","type":[]}` satisfy this subschema. | **Conservative algorithm exclusion / missing exact optional-discriminator construction.** The property-type difference is not a disjointness proof when the property is absent. Rejection is sound; the schema is neither malformed nor unsatisfiable. For this particular shape, requiring `type` and retaining both typed alternatives is an exact normalization; do not generalize that rewrite without proof. |
| mdonigian **eval-464** (1032) | `flavor_aroma` uses `^[A-Za-z\s\-\,]{8,}$`, minLength 8. The escaped comma is an identity escape. JavaScript without `u` accepts the pattern, including `abcdefgh` and eight commas; `u` rejects the escape. | **Regex dialect/adapter gap**, not expensive regex reasoning. `CONSTRUCTION_UNAVAILABLE` is reasonable for the current adapter; do not describe the source categorically as an invalid JSON Schema or silently rewrite its dialect. |
| SchemaBench-Escape-local **494** (1963) | Referenced `identifier` uses `^[[:print:]]+$`. This is not an ECMAScript POSIX printable-character class. JavaScript without `u` accepts a peculiar language (`p]` matches, ordinary `abcdefgh` does not); with `u`, parsing fails. | **Regex dialect/profile incompatibility.** The saved `INVALID_SCHEMA` needs this qualification. It is not justification to interpret the expression as the author's apparent POSIX intent. Explicitly defer this pattern/dialect. |
| **stekker_s2-ruby_PPBC.PowerProfileDefinition.schema.json** (2182) | The same absolute `…/schemas/ID.schema.json` identifier appears at root `$defs/ID`, container `$defs/ID`, and nested sequence `$defs/ID`. All three bodies are structurally identical. `…/schemas/Duration.schema.json` is also repeated twice with identical bodies. ID is a string with `[a-zA-Z0-9\-_:]{2,64}`; Duration is an integer with minimum 0. | **Bundled-resource registry restriction.** No conflicting resource bodies were found. The compiler rejects repeated identifiers even when identical; this is not evidence of two incompatible meanings. Defer duplicate-resource interning rather than claiming a semantic contradiction. |
| SchemaBench-Escape-local **287** (2243) | Reachable widget `blur` and buttons-grid action `active` have `"type":"bool"`. Draft 2020-12's type name is `boolean`, not `bool`. | **Invalid schema.** Keep rejected without repairing the benchmark. The compiler reports a resolved reference path; the original `blur` declaration is under `#/widgets/mpris/properties/blur`. |

Regex distinctions above are observations from actual JavaScript regex construction, not claims that Python regex behavior defines JSON Schema. The standard's [pattern specification](https://json-schema.org/draft/2020-12/json-schema-validation#name-pattern) identifies ECMA-262 as the recommended dialect. A selected adapter's Unicode-mode requirements must be stated separately from JSON Schema validity.

## Eight original construction-certificate review entries

| Task (case) | Saved result | What the result establishes / remaining issue |
|---|---|---|
| 110 (1270) | Compiled | Regex certificate path accepted; acceptance alone does not establish mask equivalence or end-to-end conformance. |
| doc-detective_doc-detective-common_startRecording_v2.schema.json (1438) | Compiled | Same regex-certificate caveat. |
| tim25651_create-ssh-config_schema.json (1777) | Rejected | `check-subnet` has an outer `anyOf` over an inner string `anyOf`, `enum:["ping"]`, and null. Inner alternatives are hostname, IPv4-like and simple-name patterns. **Normalization/conservative composition-gate limitation**: this local union can be flattened exactly; it does not itself require SAT search. Do not count this rejection as an inherent theoretical limitation. |
| 467 (1924) | Compiled | Regex certificate accepted; runtime verification remains separate. |
| Github_hard/o89496 (2005) | Compiled | Bounded recursive-procedure analysis accepted; does not prove runtime behavior. |
| sugyodev_fluidmemory_preferences_schema.json (2113) | Compiled | Regex certificate accepted. |
| KamauFred_Online-Library-Management-System_preferences_schema.json (2133) | Compiled | Regex certificate accepted. |
| falseh0ll0w_44_CMakePresets-v4-schema.json (2341) | Rejected | `definitions/condition` is `anyOf` over a boolean and tagged objects, with recursive child conditions. The tag values `"anyOf"`, `"allOf"`, and `"not"` are **instance strings**, not schema applicators. `true`, `{"type":"const","value":true}`, and `{"type":"not","condition":true}` illustrate alternatives. **Recursive applicator normalization/construction limitation**; the reported composition gate is not by itself proof that this schema violates the intended no-interacting-composition rule. Exact internal trigger remains unverified without compiler tracing. |

Six compiled and two rejected describes this saved group only. The certificates must be exercised by production generation before advertising these as supported end-to-end.

## Genuine unsatisfiability: 753

SchemaBench-Escape-local **753** (2198) requires root property `lwc`. That object's `required` includes `algorithm`, while its declared properties are `aead`, `hash`, `ports`, and `sca_protection`, and `additionalProperties` is false. Consequently every candidate must both contain and not contain `lwc.algorithm`. An `algorithm` property inside `aead` or `hash` cannot satisfy the parent object's requirement. **Genuine unsatisfiability**, independently of compiler behavior, recursion limits or runtime budgets.

## All 23 recursion follow-up results

These are the saved follow-up statuses, not a fresh execution. Full hash and benchmark provenance are retained in its results file.

| Task | Follow-up status | Interpretation |
|---|---|---|
| edamontology_edam-browser_ontology.schema.json | Compiled | Bounded recursive construction accepted. |
| Github_trivial/o47165 | Compiled | Same. |
| Mastriel_CuTAPI_cutmeta-schema.json | Compiled | Same. |
| 520 | Compiled | Same. |
| Github_hard/o71528 | Compiled | Same. |
| Github_hard/o53084 | Compiled | Same. |
| Github_medium/o78957 | Compiled | Same. |
| dgiaretta_OAISIF_infopackage-v1.0.schema.json | Compiled | Same. |
| 639 | Compiled | Same. |
| flag-schema.json | Compiled | Same. |
| Kubernetes/kb_221_Normalized | Compiled | Same schema hash as kb_222 below. |
| Kubernetes/kb_222_Normalized | Compiled | Duplicate accepted schema, separate benchmark row. |
| 335 | Compiled | Bounded recursive construction accepted. |
| Kubernetes/kb_494_Normalized | Compiled | Same. |
| Kubernetes/kb_496_Normalized | Compiled | Same. |
| Kubernetes/kb_196_Normalized | Compiled | Same. |
| Kubernetes/kb_1161_Normalized | Compiled | Same. |
| JsonSchemaStore/cloudformation | Compiled | Same. |
| germanbisurgi_jedi_meta-schema.json | Construction unavailable | General uniqueness exclusion; detailed below. |
| Github_hard/o36016 | Unsupported combination | Optional discriminator / overlapping closed-object alternatives; detailed below. |
| 87 | Unsupported combination | Overlapping open-object `oneOf`; detailed below. |
| 400 | Construction unavailable | Local presence-XOR plus typed siblings construction gap; detailed below. |
| 459 | Construction unavailable | Repeated compatible `allOf` intersection construction gap; detailed below. |

### Five remaining errors: concrete causes

- **germanbisurgi_jedi_meta-schema.json:** `$defs/schema/properties/enum` is an array with `minItems:1`, `uniqueItems:true`, and no `items` restriction. Its values may therefore include arbitrary nested objects and arrays. This reaches **general JSON-value uniqueness, an explicitly deferred algorithm domain**. `[{"x":[1]},{"x":[2]}]` is allowed, but two copies of `{"x":[1]}` are not. Restricting items to scalars would discard source alternatives. This error is not a failure to find a recursive base case.
- **Github_hard/o36016:** `definitions/fields/oneOf` has eleven field variants. Each declares a `type` enum but requires only `label`; all close additional properties. `{"label":"L"}` matches many alternatives and is invalid. `{"label":"L","type":"text"}` is valid. Furthermore, `{"label":"L","suggestions":[]}` can distinguish the text branch **without** a tag, so requiring `type` globally would lose a valid alternative. **Conservative exact-partition algorithm exclusion**; support requires preserving untagged distinguishing-key cases, not merely attaching a tag.
- **87:** `$defs/assertionPredicate` is `oneOf` over a string, an open object requiring `and`, and an open object requiring `or`; the latter properties are arrays of recursive predicates. `{"and":[]}` and `{"or":[]}` are valid, while `{"and":[],"or":[]}` matches both and fails. **Overlapping-object exact-partition limitation**, not an unsatisfiable schema. A local presence-XOR construction is possible but the saved compiler does not certify it here.
- **400:** `definitions/counter_modifier` declares typed fields and `oneOf` over required lists `[counter_key,operation,value]` and `[counter_key,operation,counter_value]`. `{"counter_key":"c","operation":"set","value":1}` is valid; adding `"counter_value":"other"` makes both branches match and is invalid. **Profile construction/normalization limitation:** the common siblings must intersect the exclusive required-field choices. This particular local XOR is tractable; the recorded error does not establish general out-of-scope composition.
- **459:** the Sticky definition is `type:object` with `allOf:[ref(expressions), properties(id:string), ref(expressions), properties(id:string)]`. `expressions` is an open object with optional language-expression properties. Repetition is idempotent, and `{"id":"s"}` satisfies the local intersection. **Profile construction/normalization limitation:** merge compatible intersections and retain referenced optional properties. This is not by itself an incompatible intersection or a proof of hard constraint solving. Whole-root support would still need checking after this first blocker.

Examples in these bullets are instances of the named subschema, not fabricated claims of complete root witnesses.

## MVP disposition

Keep malformed `bool` and the independently contradictory 753 rejected. Keep general arbitrary-value uniqueness deferred. Describe optional-tag/overlapping-object cases as exact-construction exclusions, and describe regex, identical resource bundling, and compatible local composition failures as implementation/profile limitations. None of the latter should be reported as a theorem that JSON Schema generation is intractable.

No new feature implementation is prescribed by this review. The supported-domain boundary and exclusions should be explicit in results; pending local construction work can remain future work. Compilation acceptance, mask preparation, schema-valid completion and semantic correctness remain separate measurements.
