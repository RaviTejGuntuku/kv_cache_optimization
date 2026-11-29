# Explicit format annotation policy

The default compiler profile treats `format` as an annotation in supported
Draft-04, Draft-07 and Draft 2020-12 schemas. The artifact now records
`format_mode: "annotation"`. The original attribute remains in `source_schema`
and can inform a model prompt; it does not constrain the runtime language.

Thus `{"type":"string","format":"email"}` admits `"not an email"` in this
profile. `type`, length, pattern and other supported assertions remain enforced.
Malformed non-string format attributes are rejected. Instance-valued payloads
such as `enum: [{"format":4}]` are not confused with schema keywords.

Draft-04 explicitly permits disabling format validation, and custom format
attributes need an agreement between implementations. See the official
[Draft-04 validation specification §7.2](https://json-schema.org/draft-04/draft-fge-json-schema-validation-00).
This implements the project's already declared default; it does not claim
Format-Assertion vocabulary support. Required assertion vocabularies still fail
compilation instead of silently being converted to annotations.

D14's original custom `format: "textarea"` is therefore accepted as an annotation.
Other D14 blockers, including the checked Draft-04 integer adapter and independent
nested choices, are separate. Tests compare unformatted and formatted strings
against an independent validator without a format checker, across all three
supported dialects.
