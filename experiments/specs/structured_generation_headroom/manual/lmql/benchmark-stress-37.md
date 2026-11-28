# Task37 — Table Schema

Source: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-37.schema.json`, Draft04. Root required fields is a native JSON array hole. Manually authored completed-value routines in `manual_lmql_checks_c.py` enforce field alternatives; the native tail preserves optional known properties and open extras. No schemas or schema keyword dictionaries enter the generation runtime.

| Requirement | Encoding |
|---|---|
| Root object/required nonempty fields | Literal root scaffold; native array syntax/type plus completed-value minItems |
| Fifteen field anyOf alternatives | `_37_field` tests all actual branches, without choosing a convenient subtype |
| Optional type in string/number branches | Those branches require only name |
| Formal name/title/description/rdfType string properties | Explicit string checks; annotation-key names are not discarded |
| Subtype-specific format/bareNumber/decimalChar/groupChar/boolean arrays | Explicit per-branch checks; date/time/datetime format schemas with only context assert nothing |
| Constraints object, known booleans/bounds/pattern/length fields | Handwritten subtype-specific checks; open extras remain unrestricted |
| Unique enum arrays of arbitrary recursively structured JSON | Structural JSON equality; object key order ignored, booleans differ from numbers, mathematically equal numbers compare equal |
| Draft04 integer types | Integer checks require actual parsed integer values, rejecting integral float spellings where the oracle does |
| primaryKey string or nonempty unique string array | Completed-value disjoint alternatives |
| foreignKeys nonempty array and exact pair alternatives | `_37_foreign` actual branch XOR |
| Local foreign-key fields arrays | May be empty and have duplicate strings; the original item-level minItems/uniqueItems do not constrain string items |
| Reference fields array | Actual nonempty/unique string array assertion retained |
| missingValues nonempty string array | Explicit completed-value checks |
| Root/field/constraints/reference open objects | Only known properties checked, arbitrary extras retained |

Root punctuation, native JSON syntax/types and canonical key uniqueness are prefix constrained. All subtype assertions and structured uniqueness are **completed-value terminal checks**. Invalid completed fields or optional values raise `ManualConstraintDeadEnd`; raw partial is saved and the failed attempt counts, with no retry or repair. Canonical root required-key order and shared JSON serialization preserve every permitted decoded value.

CPU native positive and negative fields-array fixtures passed; the invalid empty array propagates as `constraint_failure`. Original-validator probes agree on omitted type, arbitrary nested enums, duplicate reordered objects, boolean/number distinctions, Draft04 integral-float rejection, open constraint fields, foreign-key empty arrays and annotation-only formats. No GPU or accuracy measurement.


Child calls use the standard native SDK with full current PREFIX, same model, output_writer and max_len. The parent emits returned suffixes once. Post-migration terminal-control CPU fixtures pin child values through native fixture queries, retain all handwritten checks, and verify positive output plus explicit failed attempts with nonempty raw partials. Native JSON primitives have separate shared tests; fixture narrowing is absent from saved generation programs.
