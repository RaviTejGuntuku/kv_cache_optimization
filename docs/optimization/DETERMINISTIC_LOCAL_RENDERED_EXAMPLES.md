# Deterministic local prompts: rendered examples

Reconstructed from saved native hole metadata and the unchanged source schemas. No model execution. Historical context is not modified.

## M-eval-364 — /collection_gps/accuracy_m

Before (reconstructed legacy local question):
```text
Does the request and source support including this optional field? Return its value when supported, or the missing marker when absent or explicitly excluded.
Field: /collection_gps/accuracy_m
Restrictions: value type: number
Restrictions: value type: number; at least: 0
Answer: The supported field value as JSON, without a wrapper (scalar or simple array, as allowed by the restrictions). If information is missing or the request excludes the field: {"missing":true}. An explicitly supported null, false, zero, or empty string or array is present; return that value itself. For an array, include every requested source-supported item. The missing sentinel is an object, distinct from the supported scalar or array.
```

After:
```text
Extract /collection_gps/accuracy_m from the source.
Effective answer constraints (schema and execution): value type: number; at least: 0
Return a JSON number. If not supplied, return {"missing":true}.
```

## M-eval-296 — /bark_integrity_score

Before (reconstructed legacy local question):
```text
What value does the request and source support for this field?
Field: /bark_integrity_score
Restrictions: value type: integer; Numeric constraints: (value type: integer; at least: 0; at most: 10.0)
Restrictions: value type: integer; at least: 0; at most: 10
Answer: The field value as JSON, without an enclosing field-name object.
```

After:
```text
Extract /bark_integrity_score from the source.
Effective answer constraints (schema and execution): value type: integer; at least: 0; at most: 10.0
Return a JSON integer.
```

## M-eval-296 — /pit_batch

Before (reconstructed legacy local question):
```text
What value does the request and source support for this field?
Field: /pit_batch
Restrictions: value type: string; text matches regular expression "^PB-[A-Z0-9]{5}$"; minimum character count: 0
Restrictions: value type: string; text matches regular expression "^PB-[A-Z0-9]{5}$"
Answer: The field value as JSON, without an enclosing field-name object.
```

After:
```text
Extract /pit_batch from the source.
Effective answer constraints (schema and execution): value type: string; text matches regular expression "^PB-[A-Z0-9]{5}$"; minimum character count: 0
Return a JSON string.
```

## M-eval-272 — /complications

Before (reconstructed legacy local question):
```text
Does the request and source support including this optional field? Return its value when supported, or the missing marker when absent or explicitly excluded.
Field: /complications
Restrictions: value type: array; minimum item count: 0; maximum item count: 16; each item: (any value); all items must be distinct
Restrictions: value type: array; each item: (value type: string); all items must be distinct
Answer: The supported field value as JSON, without a wrapper (scalar or simple array, as allowed by the restrictions). If information is missing or the request excludes the field: {"missing":true}. An explicitly supported null, false, zero, or empty string or array is present; return that value itself. For an array, include every requested source-supported item. The missing sentinel is an object, distinct from the supported scalar or array.
```

After:
```text
Extract all /complications supplied by the source.
Effective answer constraints (schema and execution): value type: array; each item: (any value); all items must be distinct; each item: (value type: string); minimum item count: 0; maximum item count: 16
Return a JSON array. If not supplied, return {"missing":true}. Include all requested source-supported items; do not add filler. Preserve source order unless another order is requested.
```

## T09 — /cut_units/0

Before (reconstructed legacy local question):
```text
What value does the request and source support for this field?
Field: /cut_units/0
Restrictions: Canonical item constraints: (value type: object; other fields: (no permitted value); field "unit_id": (value type: string; text matches regular expression "^CU-\\d{2}$"); field "unit_area_ha": (value type: number; at least: 0.1); field "retention_type": (value type: string; one of "riparian_buffer", "patch_retention", "single_tree"); field "slopes": (value type: object; other fields: (no permitted value); field "average_percent": (value type: number; at least: 0.1; at most: 100); field "max_percent": (value type: number; at least: 0.1; at most: 100); include fields average_percent); include fields unit_id, unit_area_ha); value type: object
Restrictions: value type: object; other fields: (no permitted value); field "unit_id": (value type: string; text matches regular expression "^CU-\\d{2}$"); field "unit_area_ha": (value type: number; at least: 0.1); field "retention_type": (value type: string; one of "riparian_buffer", "patch_retention", "single_tree"); field "slopes": (value type: object; other fields: (no permitted value); field "average_percent": (value type: number; at least: 0.1; at most: 100); field "max_percent": (value type: number; at least: 0.1; at most: 100); include fields average_percent); include fields unit_id, unit_area_ha
Answer: The field value as JSON, without an enclosing field-name object.
```

After:
```text
Extract record /cut_units/0 from the source.
Effective answer constraints (schema and execution): - "unit_id" (required): value type: string; text matches regular expression "^CU-\\d{2}$"
- "unit_area_ha" (required): value type: number; at least: 0.1
- "retention_type" (optional): value type: string; one of "riparian_buffer", "patch_retention", "single_tree"
- "slopes" (optional): value type: object; other fields: (no permitted value); field "average_percent": (value type: number; at least: 0.1; at most: 100); field "max_percent": (value type: number; at least: 0.1; at most: 100); include fields average_percent
Object constraints: value type: object; other fields: (no permitted value)
Return a JSON object.
```
