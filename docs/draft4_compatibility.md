# Checked Draft-04 compatibility

The compiler now accepts a deliberately checked Draft-04 subset. This unlocks
**D15, the unchanged original GeoJSON schema (`Github_medium/o19022`)**, in the
supplemental development corpus. The source schema remains unchanged in the
artifact. This is not full Draft-04 support.

## Translation

- Boolean `exclusiveMinimum`/`exclusiveMaximum` become numeric exclusive bounds
  only when true; their accompanying inclusive bounds are then removed.
- `additionalItems` is ignored when `items` is a single schema or absent, as
  required by Draft-04. Tuple-form `items` remains explicitly unsupported.
- Local JSON Pointer references resolve before the final dialect translation.
  Definitions are checked before resolution; targets inside extension containers
  are checked after resolution as well.
- Ordinary object, string, number, array, enum and applicable Boolean-combination
  assertions retain their meaning and use the existing typed compiler passes.

The adapter rejects resource identifiers/scoping, dependencies, mixed
dialects and tuple-form items. Positive integer fields/items now use the checked
[integer wire adapter](draft4_integer_wires.md); finite/composed lexical-integer
contexts remain unsupported. It does not equate Draft-04 integer representation
with Draft 2020-12 mathematical integrality.
Keywords introduced in later drafts are rejected when encountered as schema
keywords; they are not accidentally enforced as Draft-04 assertions. Enum and
annotation payloads remain opaque. Boolean schemas are accepted only in the
legacy locations that permit them (`additionalProperties`/`additionalItems`).
Reference assertion siblings are ignored according to the legacy dialect.

## Evidence

`implementation/tests/test_draft4.py` compares generation probes against
`jsonschema.Draft4Validator` applied to the **original** schema. D15 probes cover
all six geometry alternatives and failures for unknown tags, coordinate lengths,
line lengths and ring lengths. Descriptions such as “closed ring” do not create
assertions absent from the actual schema.

At this adapter’s initial checkpoint, the supplemental compiler audit increased
from **14 to 15 compiled schemas out
of 25**. Five target-success cases still fail compilation. D24 already compiled
despite its old rejection expectation; that expectation is not silently changed.
Compiler acceptance is not a model-generation success measurement. The completed
v25 GPU results predate this adapter and the deterministic intersection changes.

Semantics follow the official [Draft-04 validation specification](https://json-schema.org/draft-04/draft-fge-json-schema-validation-00),
particularly sections 5.1.2–5.1.3 and 5.3.1.

Format handling now follows the explicit [annotation-only profile](format_annotation_policy.md).
