# Draft 2019-09 local closure adapter

The adapter now supports local `unevaluatedProperties` and `unevaluatedItems`
rules, including typed rules, while preserving the original schema in the artifact.
Generation uses the existing static closure constructors; no runtime search or
validation-and-retry loop is added.

For example, this original 2019-09 tuple admits `[]` and `["head"]`, but rejects
`["head", null]`:

```json
{
  "$schema": "https://json-schema.org/draft/2019-09/schema",
  "type": "array",
  "items": [{"const": "head"}],
  "unevaluatedItems": false
}
```

Adding explicit `additionalItems: true` admits the extra item. The adapter must
therefore preserve the distinction between an absent tail keyword and an explicit
true tail, even though both allow arbitrary extra items without an unevaluated rule.
Tuple translation now omits modern `items` when legacy `additionalItems` is absent.

Local closure combined with same-location references, choices, conditional or
dependency applicators, or `contains` remains unsupported by this adapter.
A resolved reference to a self-contained local closure is supported. In particular,
2019-09 `contains` must not acquire 2020-12 evaluated-position semantics accidentally.
These are conservative adapter boundaries, not claims that every rejected case is hard.

Evidence: 13 focused tests across `test_draft2019` and `test_legacy_tuples` pass,
including original-dialect independent validation of positive and negative native
generation probes, open/closed/typed tails, nested children, static references,
and recursive legacy tuples. Broader regression remains a separate gate.

Standards: [2019-09 unevaluated items](https://json-schema.org/draft/2019-09/json-schema-core#rfc.section.9.3.1.3)
and [2020-12 migration notes](https://json-schema.org/draft/2020-12/release-notes).
