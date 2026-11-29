# Task36 — chatbot menus

Source: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-36.schema.json`, Draft04. The program supplies the root menu key, generates a native JSON object subtree, and runs the manually authored `check36_menu` in ordinary LMQL program control. Open root extras use shared native JSON generation. No runtime schema interpreter, jsonschema call, custom constraint/mask operator, repair, or retry is used.

| Requirement | Encoding |
|---|---|
| Root object and required menu | Literal scaffold and native object subquery |
| menu.entries required, lengths1–5 at every level | Completed-value `_36_entries` checks |
| Exact reply/action/menu oneOf at each permitted level | Completed-value `_36_entry` counts actual valid branches |
| Maximum menu hierarchy L0/L1/L2 | Explicit level-specific branch availability; arbitrary extras remain recursively open |
| displayText and nested data/title/description/parameter/subject bounds | Completed-value decoded Unicode length checks |
| suggestion optional postback with required data | Completed-value `_36_suggestion` |
| Action-family exact oneOf and nested exact alternatives | Completed-value `_36_action`, URL/dialer/map/calendar/compose/device/settings helpers |
| Location coordinate-pair versus query exclusivity | Actual required-pair validity XOR query presence, with all present property types checked |
| Open objects throughout | Checks inspect only formal known properties; no opposite-key presence prohibition invented |
| Nonstandard nested definition containers | Manually resolved reference targets, not treated as absent assertions |
| URI/date-time formats | Not asserted, matching the oracle policy |

JSON syntax, root key scaffolding, object type and canonical key uniqueness receive native prefix constraints. All menu-specific semantic assertions use **completed-subtree terminal enforcement**, not prefix masks. Failure raises `ManualConstraintDeadEnd` with path menu; it is a failed attempt, raw partial text is preserved, and generation is not retried. An invalid opposite-key value may legally coexist with the selected branch; the checker counts branch validity rather than forbidding that key.

Canonical required root key order and shared JSON spelling only restrict serialization. Every formally allowed optional property, open extra, branch and nested value remains a choice. Native CPU fixtures exercised one valid and one invalid menu through upstream LMQL; valid output passed the original validator and invalid completion propagated as `constraint_failure`. Independent original-validator probes cover menu depths/bounds, open opposite-key cases, URL variants, map exclusion and dialer alternatives. Finite probes are evidence, not an exhaustive proof. No GPU used.


Child calls use the standard native SDK with full current PREFIX, same model, output_writer and max_len. The parent emits returned suffixes once. Post-migration terminal-control CPU fixtures pin child values through native fixture queries, retain all handwritten checks, and verify positive output plus explicit failed attempts with nonempty raw partials. Native JSON primitives have separate shared tests; fixture narrowing is absent from saved generation programs.
