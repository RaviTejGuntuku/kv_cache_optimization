# Conservative conditionals: scope and benchmark screening

Date: 2026-11-24. Conservative alternative A is selected for now; see
[design §9](json_generation_design.md#9-conditional-support-two-alternatives).
This is a source-schema shape screen, **not an implemented compiler or a proof of
coverage**. Numeric assertions and existing applicator/ref restrictions are separate.

## 1. What the restriction buys us

Compile a small table per controlling field: each finite value maps to required/
forbidden fields and allowed value domains. The model selects a safe controller
value; the deterministic runtime applies the table. No SAT solving at runtime and
no global list of all assignments. Soundness still requires exact compatibility
checks against ordinary constraints before accepting a schema.

| Pattern | Initial policy | Reason |
|---|---|---|
| Required Boolean/enum field controls presence of another field | Accept if base constraints are compatible | Finite case analysis |
| Required Boolean/enum field narrows another field to a scalar enum/const | Accept if base constraints are compatible | Finite intersections |
| Other fields remain optional or have multiple values | Retain model choices | A requirement does not imply exclusion, and a type does not determine a value |
| Separate groups affect disjoint fields | Allow after checking no other constraints connect them | Compile separate tables |
| Optional controlling field | Reject initially | Presence becomes another controlling decision; tractable extension possible |
| Multi-field, regex, numeric or arbitrary-schema guard | Reject initially | Outside the selected guard recognizer |
| Branch introduces a nested object schema or changes array requirements | Reject initially | Outside the selected consequence recognizer; not necessarily hard |
| Consequences change a controller, chain into another group, or groups share targets | Reject initially | Avoid general joint feasibility analysis |

## 2. Corpus counts

The screen traverses actual schema locations (including definitions), not keyword
text in examples/descriptions. Every inspected schema hash matches the earlier
corpus inventory. All JSONSchemaBench rows are matched by identifier **and hash**:
some identifiers repeat within a split and must not be collapsed.

| Cached corpus | Total | No explicit `if` | All explicit conditional shapes fit | At least one shape outside restriction |
|---|---:|---:|---:|---:|
| Benchson create/test | 150 | 149 | 0 | 1 |
| mdonigian | 500 | 399 | 17 | 84 |
| ExtractBench | 5 schemas | 5 | 0 | 0 |
| JSONSchemaBench, all ten cached test splits | 2,855 | 2,839 | 1 | 15 |
| SchemaBench Complex, downloaded subset | 888 | 859 | 2 | 27 |
| SchemaBench Escape, local model-schema split | 825 | 796 | 0 | 29 |

Interpretation: the strict rule excludes the *written conditional form* of 84/101
mdonigian schemas containing explicit `if` (84/500 of the full inspected pool).
It leaves 17/101 as candidates; other compiler checks can still reject those.
No impact is observed for conditionals in the five ExtractBench schemas.

Do not add these losses to the prior composition losses: they overlap. No combined
acceptance percentage is claimed. This screen does not inspect all semantic ways
to encode conditionals using `dependentSchemas`, `not`, or unions.

Limits:

- Definitions are counted even if unused. Reachability and exact normalization
  may remove some screened-out cases; these are not lower bounds on unavoidable loss.
- References are not expanded here. No-explicit-`if` does not rule out a conditional
  in an external schema. Prior unresolved/recursive flags are retained per row.
- Local required/domain declarations are collected only from the current object
  and plain conjuncts. Full reference, dialect and base-constraint reasoning remains
  a compiler obligation; older drafts are not silently relabeled as 2020-12.
- Complex has 888/936 listed files; 48 larger files were not downloaded in the earlier
  selection. Escape examines `model_schema`, not `verify_schema`. Custom is uninspected.
- These counts describe conditional syntax, not runtime violations, semantic quality,
  numeric-feature coverage or acceptance by an implemented generator.

## 3. Concrete benchmark examples

Full original schemas with hashes and reasons are saved in
[the example artifact](conservative_conditional_examples.json).

### Fits: mdonigian `eval-257`

Full original schema:

```json
{
  "type": "object",
  "properties": {
    "freshwater_influence": {"type": "boolean"},
    "turbidity_ntu": {"type": "number"},
    "sedimentation_rate": {"type": "number"},
    "salinity_psu": {"type": "number"}
  },
  "required": ["freshwater_influence", "sedimentation_rate"],
  "if": {"properties": {"freshwater_influence": {"const": true}}},
  "then": {"required": ["turbidity_ntu"]},
  "else": {"required": ["salinity_psu"]}
}
```

Valid reference instance:

```json
{"freshwater_influence": true, "turbidity_ntu": 12.5, "sedimentation_rate": 0.8}
```

Removing `turbidity_ntu` makes this instance invalid. With
`freshwater_influence: false`, `salinity_psu` is required instead. The other field
is not forbidden: both may be included. Number types here are not numeric range
or arithmetic assertions.

### Fits: JSONSchemaBench `Github_medium/o58453`

At `definitions.project`, `projectType` is required with enum
`["application", "library"]`. The conditional is:

```json
{
  "if": {"properties": {"projectType": {"const": "library"}}},
  "then": {"not": {"required": ["i18n"]}}
}
```

Valid full instance: `{"version":1,"projects":{"demo":{"root":"","projectType":"library"}}}`.
Adding `"i18n": {}` to that library project is invalid. This conditional shape
fits; whole-schema support still needs the other feature checks.

### Outside: mdonigian `eval-276`

Its washed-rind conditional fits. Its second conditional is:

```json
{
  "if": {
    "properties": {"pasteurization_status": {"const": "raw"}},
    "required": ["pasteurization_status"]
  },
  "then": {"required": ["batch_trace_code"]}
}
```

`pasteurization_status` has enum `["raw", "pasteurized"]` but is **optional at the
root**. The guard's `required` tests presence; it does not globally require the field.
Thus the full schema falls outside our initial required-controller restriction.
This is a deliberate coverage sacrifice, not a SAT-hard example.

Valid full instance:

```json
{
  "affineur_id": "AF123",
  "cheese_varietal_code": "TOMME-07",
  "rind_treatment": "washed",
  "wash_frequency_days": 3,
  "pasteurization_status": "raw",
  "batch_trace_code": "BT-20250304-77"
}
```

Removing `batch_trace_code` alone is invalid. Removing both it and
`pasteurization_status` is valid. Supporting an explicit absent controller state
is a plausible future extension, not selected in these counts.

### Outside: Benchson `anywork-ac-1.0`

Actual purpose: when `ctype` is `"swagger-codegen"`, require a `swagger-codegen`
configuration object with `actions`. Here `ctype` is an unrestricted string,
and the consequent defines a nested object/array schema. Both exceed this initial
fragment. The schema also has external references, independently unresolved here.
This is an ordinary configuration pattern we sacrifice, not a demonstrated hard case.

### Outside: mdonigian `eval-064`

`collection_method="aerial"` imposes a number type and `minimum: 100` on
`location.elevation_m`. This is nested branch refinement and a numeric assertion;
it is outside both the initial conditional fragment and the earlier numeric scope.
Do not count it as an additional numeric-independent coverage loss.

## 4. Evidence and reproduction

Run:

```sh
.venv-structured-gen/bin/python -m benchmarking.grammar_headroom.audit_conservative_conditionals
```

[Per-row results](conservative_conditionals_audit.json) record schema hashes,
conditional paths and reasons. Inputs are the same pinned/cached pools listed in
[the design](json_generation_design.md#8-evidence-and-reproducibility) and
[the earlier audit](choice_interaction_coverage.md). No model calls were made.

The original `eval-257`, `eval-276` and Angular schemas and the positive/negative
instances above were checked using Python `jsonschema` (the declared dialect where
present; Draft 2020-12 otherwise). This verifies examples, not the screening algorithm's
ability to certify arbitrary generation plans.
