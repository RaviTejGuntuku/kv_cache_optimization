# Draft-07 local named identifiers

The static resolver now supports Draft-07 plain-name `$id` declarations such as
`"#address"`, referenced through `"$ref":"#address"` or a JSON Pointer. Names
are indexed only at schema locations in the current resource. Different resource
URIs remain explicit unresolved boundaries. No reference lookup occurs at runtime.

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "definitions": {
    "color": {"$id":"#color", "enum":["red","blue"]}
  },
  "type":"array", "items":{"$ref":"#color"}
}
```

Both `[]` and `["red","blue"]` are valid; `["green"]` is invalid. References
resolve before the typed schema passes; the original schema stays in the artifact.

The implementation accepts the Draft-07 name alphabet, diagnoses duplicate names,
decodes reference fragments once, and does not interpret `$anchor` as a Draft-07
keyword. `$id` beside `$ref` does not declare an anchor or change the reference
scope. Identifiers inside instance-valued annotations or unknown extension
containers are not indexed. This includes `$defs`, which is not the Draft-07
definitions keyword. These dialect rules follow the official
[Draft-07 core specification, §§8.2–8.3](https://json-schema.org/draft-07/draft-handrews-json-schema-01).

## D12 remains a compatibility question

The original D12 campaign template declares `$id` values such as
`"#/properties/document"`. Section 8.2.3 leaves the effect of nonempty fragments
outside the plain-name syntax undefined. The compiler now reports
`UNSUPPORTED_DIALECT` at that declaration, rather than the generic nested-resource
constructor diagnostic.

This does not remove D12 from the target corpus, rewrite its schema, mark it
passed, or decide that we will never support it. Supporting these identifiers
would need an explicit compatibility interpretation, separate from the claim of
standard-defined semantics. D12 also requires object-valued matching construction.
The diagnostic is preserved in
`experiments/results/pilot_20261126_legacy_anchors/d12-diagnostic.json`.

Supplemental acceptance remains **17/25**. This change adds standard local-name
resolution; it is not a new GPU result or a solution to recursive/resource-URI
resolution. Tests cover independent Draft7Validator agreement, pointer/name aliases,
percent-encoded names, resource boundaries, duplicates and opaque payloads.
