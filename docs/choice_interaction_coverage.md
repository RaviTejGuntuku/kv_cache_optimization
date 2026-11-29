# Composition restriction: corpus screening and actual examples

2026-11-23. This follows the selected policy: reject interacting applicator
composition, not nesting or sibling placement by itself.

## Results

These are **provisional static-screen results, not implemented-compiler coverage**.
“Pass” means no interaction was found by the field-footprint rules below. “Reject”
means explicit overlapping-field composition was found. Remaining cases are not
counted as accepted. No SAT solving, candidate truncation, or compile timeout is
used to define these classifications.

| Pool | Total | Pass screen | Reject for overlapping-field composition | Needs interaction review | References/recursion deferred |
|---|---:|---:|---:|---:|---:|
| Benchson create/test | 150 | 125 | 0 | 14 | 11 |
| mdonigian | 500 | 499 | 1 | 0 | 0 |
| ExtractBench | 5 schemas | 5 | 0 | 0 | 0 |
| JSONSchemaBench test | 2,855 | 2,507 | 5 | 223 | 120 |
| SchemaBench Complex subset | 888 | 692 | 4 | 112 | 80 |
| SchemaBench Escape local | 825 | 627 | 2 | 125 | 71 |

The Complex pool is 888/936 listed files (prior size-filtered download). Escape
uses local `model_schema` records, not its additional `verify_schema` constraints.
Custom is not included. ExtractBench counts schemas, not documents. Other schema
features, malformed source cases, numeric assertions, and dialect support are
outside this composition screen.

## Examples from each pool

All identifiers below refer to inspected corpus records. Schema excerpts retain
their operative keywords; unrelated fields are omitted. Full original payloads
and hashes are saved in [sample schemas](choice_interaction_examples.json).

| Pool | Passing example | Rejected example |
|---|---|---|
| Benchson | `jasmine`: root `allOf` combines configuration definitions; the `seed` field has `anyOf` string/number/null. No other conjunct constrains that seed choice. | None established by this screen. 25 cases remain unresolved. |
| mdonigian | `eval-302`: `allOf` controls juvenile/adult requirements; sibling `oneOf` controls `telemetry_tag.type`. Different fields. | `eval-318`: `allOf` conditionals and sibling `oneOf` both read/constrain `sample_type`. |
| ExtractBench | Résumé `skills`: one `anyOf` permits string array, category-to-array object, or null. Research `venue`: string/null. | None; all five schemas pass this composition screen. |
| JSONSchemaBench | `Github_easy/o6187`: `allOf` requires `resultPath` and separately contains `anyOf` requiring device tags or IDs. | `Github_hard/o55657`: service constraints and alternative image/build rules combine on `image`, `build`, and `dockerfile`; also nested negated alternatives on those fields. |
| SchemaBench Complex | `128technology_interfacemaps_devicemap-schema.json`: an Ethernet interface has a standalone PCI-address-versus-VM-bus-ID `oneOf`; single-operand reference wrappers are transparent. | `demo-rodv_elasticsearch_changelog-schema.json`: sibling `anyOf` and `allOf` both condition requirements on changelog `type`. |
| SchemaBench Escape | Row 15 (zero-based), `JAR v0.0.1 Schema`: standalone `oneOf` requires archive `hash` or `content`. | Row 234 (zero-based): filter `anyOf` requires whitelist/blacklist/users, while `not(allOf(...))` forbids whitelist and blacklist together. The same presence choices are constrained twice. |

### Passing: JSONSchemaBench `o6187`

Exact root applicator excerpt:

```json
{
  "allOf": [
    {"required": ["resultPath"]},
    {
      "anyOf": [
        {"required": ["deviceTags"]},
        {"required": ["deviceIds"]}
      ]
    }
  ]
}
```

This is nested but the first conjunct does not constrain tags-versus-IDs.
A valid complete instance of the original schema is:

```json
{"resultPath": "out.json", "deviceIds": ["device-1"]}
```

### Passing: SchemaBench Escape row 15

Exact `properties.archive.oneOf` excerpt:

```json
[
  {"required": ["hash"]},
  {"required": ["content"]}
]
```

This is one applicator. It requires exactly one of the two fields; it does not
compose with another applicator. The Escape task's special-token requirement
is evaluated separately, not by this composition analysis.

### Rejected: SchemaBench Escape row 234

Exact applicator excerpt from `properties.monitor.properties.filters`:

```json
{
  "anyOf": [
    {"required": ["whitelist"]},
    {"required": ["blacklist"]},
    {"required": ["users"]}
  ],
  "not": {
    "allOf": [
      {"required": ["whitelist"]},
      {"required": ["blacklist"]}
    ]
  }
}
```

The `anyOf` and negated `allOf` constrain the same field-presence choices.
Rejection is due to that interaction, not the mere existence of `not`.

### Rejected: mdonigian `eval-318`

One representative branch from each original root applicator:

```json
{
  "if": {"properties": {"sample_type": {"const": "soil"}}},
  "then": {"required": ["horizon_sequence"]}
}
```

```json
{
  "properties": {"sample_type": {"const": "soil"}},
  "required": ["sample_type"]
}
```

The first is inside root `allOf`; the second is inside root `oneOf`.
Both concern `sample_type`. This differs from `eval-302`, where the applicators
concern age-related fields versus telemetry fields. No general redundancy
elimination or equivalent rewrite is performed in this audit.

## Method and limits

The script follows supported local static references, ignores single-operand
wrappers, and records field paths read or constrained by each applicator.
It distinguishes different construction branches and different instance locations.
For an enclosing `allOf`, it compares the nested choice with the *other* conjuncts,
not with the enclosing operator's union of all fields.

It flags explicit overlapping named fields between conjunctive applicator
contexts. It sends ambiguous same-value nesting, shared root assertions,
wildcard/array scope overlaps, embedded resource IDs, and reused definitions in
different constraint contexts to review. In particular, choosing string versus
object and then choosing object fields is not automatically rejected as the same
choice merely because both operators occur on the same instance.

This remains a structural approximation. It does not prove semantic independence,
compute branch feasibility, remove all redundant constraints, or model every
interaction through non-applicator keywords. It is not a full dialect-aware
reference resolver (in particular, older-draft `$ref` sibling behavior is not
implemented). Source mistakes or optional/unreachable branches can affect flags.
The precise compiler acceptance rule and final coverage remain to be established.

Prior same-instance/nesting tables are not acceptance figures for this policy.
Some previously reported rejects are now passes (e.g. Jasmine); others are review
cases rather than definite rejects. Grunt's static `events` example is separate,
but its whole schema includes dynamic target scopes, so it remains in review.

## Reproduction

```sh
.venv-structured-gen/bin/python -m benchmarking.grammar_headroom.audit_choice_interactions
```

The script consumes the original audit's source paths/hashes. Its focused checks
cover independent fields, overlapping conjuncts, separate sibling rules, and
ambiguous same-instance cases. The prior source metadata is in
[composition audit](composition_patterns.md).

- [All per-case results and reasons](choice_interactions.json)
- [Full sampled schemas and hashes](choice_interaction_examples.json)
