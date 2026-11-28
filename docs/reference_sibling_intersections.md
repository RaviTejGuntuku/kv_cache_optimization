# Constraints beside static references

The compiler enforces assertion siblings of `$ref` under Draft 2020-12. It resolves
the reference and routes the conjunction through the existing typed normalization
and intersection passes. It does not merge object-property maps blindly or choose
one witness. All supported alternatives survive the intersection.

```json
{
  "$defs": {"label": {"enum": ["a", "bb", "cc", "ddd"]}},
  "$ref": "#/$defs/label",
  "minLength": 2,
  "maxLength": 2
}
```

Both `"bb"` and `"cc"` remain reachable; `"a"` and `"ddd"` are excluded. A
reference containing one choice may intersect deterministic sibling constraints.
Two interacting choice systems remain outside the current composition policy.
Unsupported assertions are rejected, not silently discarded. Reference fragments
are percent-decoded once, including when a sibling intersection is introduced.

This is compile-time work. Existing native plans and token masks execute the
result; no runtime reference resolver, SAT search, or retry is introduced.
Recursive references still require the planned bounded recursive procedures.

The dialect distinction is deliberate: [Draft 2020-12 §8.2.3.1](https://json-schema.org/draft/2020-12/json-schema-core#section-8.2.3.1)
permits siblings; [Draft-07 §8.3](https://json-schema.org/draft-07/draft-handrews-json-schema-01#rfc.section.8.3)
ignores them. Checked legacy adapters retain their dialect behavior rather than
applying the modern rule retroactively. Dialect/schema validation still runs.

Tests compare native acceptance to the independent dialect validator for finite
intersections, string lengths, legacy behavior, and a single constrained choice;
they also retain explicit composition and cycle errors.
