# Frozen development suite v1

**Supplemental only:** the main development target is now the [24 original benchmark contract tasks](../benchmark_contract_tasks/README.md). These examples are not counted toward that task total.

Selected 2026-11-25: **25 unchanged corpus schemas: 19 target successes and 6 expected errors.**

[Manifest and frozen inputs](manifest.json) contain original schemas, hashes, available upstream prompts/answers and 60 checked valid/invalid instance probes. Original schemas are unchanged; authored probes are explicitly labeled. This is a development set, not a held-out result.

| ID | Suite / original ID | Stage | Focus / expected result |
|---|---|---:|---|
| D01 | benchson / `generate_calendar_event_ede388c2` | 2 | Required strings; calendar extraction — target success |
| D02 | mdonigian / `eval-005` | 2 | Required and optional numeric telemetry — target success |
| D03 | benchson / `o12087` | 3 | Array of records; preserve omitted optional role — target success |
| D04 | mdonigian / `eval-436` | 3 | Closed object, regular pattern, numeric bound; property named required — target success |
| D05 | benchson / `partial-repo-review` | 4 | Static refs, disjoint pattern keys, type-separated oneOf — target success |
| D06 | mdonigian / `eval-323` | 4 | Boolean conditional with distinct then/else requirements — target success |
| D07 | mdonigian / `eval-255` | 4 | Optional controller: absent property still satisfies guard — target success |
| D08 | SchemaBench-Complex-subset / `eeditiones_tei-publisher-static_config-schema.json` | 4 | Presence dependency inside page dictionary — target success |
| D09 | mdonigian / `eval-032` | 5 | Unique integer tags with regex, enum and numeric bounds — target success |
| D10 | mdonigian / `eval-401` | 5 | Unique closed records; same component code with different mass is legal — target success |
| D11 | mdonigian / `eval-478` | 5 | Unique records with optional nested record — target success |
| D12 | SchemaBench-Complex-subset / `watchdogpolska_fajne-dane_campaign_template-schema.json` | 5 | contains over object-name predicate — target success |
| D13 | JSONSchemaBench-test / `Github_trivial/o64859` | 4 | Tagged state choice plus deterministic common fields — target success |
| D14 | JSONSchemaBench-test / `Github_hard/o84205` | 4 | Type-separated license choice and independent presence choice — target success |
| D15 | JSONSchemaBench-test / `Github_medium/o19022` | 4 | Required inherited GeoJSON tag and nested coordinate arrays — target success |
| D16 | ExtractBench / `research` | 3 | Research extraction structure, nested authors and nullable unions — target success |
| D17 | JSONSchemaBench-test / `Github_easy/o69958` | 6 | Productive static recursion through package arrays — target success |
| D18 | SchemaBench-Escape-local / `364` | 5 | Netlist references and escaping; min/maxContains without contains are inert — target success |
| D19 | SchemaBench-Complex-subset / `SpatialDays_sd-stac-extensions_schema.json` | 5 | Contains through refs/allOf; avoid inferring assertions from unknown keywords — target success |
| D20 | mdonigian / `eval-476` | 5 | Whole-record uniqueness includes array-valued treatment history — UNSUPPORTED_COMBINATION |
| D21 | mdonigian / `eval-346` | 1 | Tuple items without legacy dialect: invalid under default 2020-12 — INVALID_SCHEMA |
| D22 | benchson / `chrome-extension-locales-messages` | 1 | Overlapping key rules excluded by support policy — UNSUPPORTED_COMBINATION |
| D23 | SchemaBench-Complex-subset / `geotools_geotools_cql2-schema.json` | 1 | Dynamic reference excluded — UNSUPPORTED_FEATURE |
| D24 | JSONSchemaBench-test / `JsonSchemaStore/codeship-services` | 1 | Interacting composition outside accepted local rules — UNSUPPORTED_COMBINATION |
| D25 | benchson / `clasp` | 1 | Required reference bundle deliberately unavailable — MISSING_DEPENDENCY |

## How to read the expectations

- Target success is an implementation goal under an explicit, sufficient limit profile, not proof that the current feature screen establishes feasibility. D17 specifically needs the bounded-recursion constructor.
- Six error cases must be rejected without a model call. D20 can have perfectly valid JSON instances; the correct compiler outcome is unsupported combination, not unsatisfiable. D25 deliberately provides an empty external-reference bundle.
- The manifest retains full original schemas. Some stored separating witnesses target a subschema via `schema_pointer`; those prove a local distinction, not whole-document success. Complete root tasks must exercise the targeted optional field rather than avoid it.
- Benchson records preserve create-by-description input and reference JSON. mdonigian records preserve prompts and reference outputs. Ten upstream reference outputs were checked against their original schemas in annotation-only format mode.
- ExtractBench research currently has a schema and authored structural witnesses only. Its original document/reference must be obtained before claiming an ExtractBench semantic run.
- SchemaBench Escape D18 preserves `model_schema`, `verify_schema` and `special_token`; the original Escape task adapter must use all three. The synthetic escaped-string fixture is not a substitute for that original task.
- D18 deliberately has `minContains`/`maxContains` without `contains`: these do not constrain array matching or length. Empty and three-number ranges are valid. Add a separately labeled synthetic quota fixture for active `minContains`/`maxContains`; do not mislabel D18 as that coverage.
- JSONSchemaBench and SchemaBench Complex are structural tests here. Authored prompts used to activate branches are development tasks, not original semantic benchmark tasks.
- Format annotations are not assertions in this frozen profile. Add assertion-profile tests separately. Nonstandard `nullable` and `evaluation_config` annotations do not change standard type semantics.
- Absolute `/tmp` locators record provenance only. Schemas and available raw records are embedded, so replay must not depend on those temporary paths. Static external dependencies are not implicitly fetched.

## Companion scenarios (not additional corpus schemas)

| Scenario | Parent | Precisely intended check |
|---|---|---|
| Missing evidence | D01 | An authored request supplies title/date/time but explicitly states location is unknown and forbids invention: `EVIDENCE_MISSING`, no partial document |
| Source/domain conflict | D09 | An authored request requires copying breeding season B4, while the enum permits B1–B3: `SOURCE_SCHEMA_CONFLICT` |
| Feasibility limit | D16 | Set the generation cap on `/authors` to zero although `minItems` is one: `NO_INSTANCE_WITHIN_LIMITS` before model invocation |
| Answer outside limits | D01 | Exact requested title exceeds the configured string limit but the original schema allows it: `ANSWER_OUTSIDE_LIMITS`, never truncate |
| Invalid response | Any scalar/choice case | Script wrong type, malformed frame, out-of-domain index and premature stop; reject before commit |
| Operational failure | Any hole | Inject timeout/cancellation/stale response; explicit error and no cross-request state leakage |
| Active matching quota | New synthetic unit fixture | A bounded role array with `contains: {const: "admin"}`, `minContains: 1`, `maxContains: 1`: zero or two admins invalid |

Companion request text, limit units and exact budget values must be frozen during stage 1 before model experiments. These descriptions are a roadmap, not executed model tests.
