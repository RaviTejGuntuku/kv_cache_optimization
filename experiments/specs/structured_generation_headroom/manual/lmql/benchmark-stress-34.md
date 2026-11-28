# Task 34 — handwritten native LMQL

Original: `../../../20261108__schema_stress_24/schemas/benchmark-stress-34.schema.json`.

| Formal requirement | Encoding |
|---|---|
| Required publishing record, closed root | Required literal keys; native dynamic choice over remaining optional keys |
| Required details body and political | Unrestricted JSON string and both boolean values |
| Closed attachments, image, tags, government and history records | Explicit native field dispatch and required literal keys; every optional key remains selectable |
| Empty or unbounded arrays | Native opening/closing choices and loops; routes alone starts with a mandatory item |
| String/null unions | Native regex retains both disjoint types |
| Paths and GUID patterns | Manually authored scalar regexes, retaining the final newline admitted by `$` |
| Enumerations | Every original publishing app, rendering app, locale, update, phase and route value remains a native regex choice |
| Redirects unconstrained item schema | Shared native unbounded arbitrary-JSON array primitive |
| `_uniqueItems`, format, descriptions | Not promoted to assertions under the selected independent-validator policy |

Canonical property order is fixed for required keys. Optional keys remain choices with no duplicates; their native regex is constructed only from the explicit handwritten list of remaining keys. JSON whitespace and integer spelling are canonical. This is procedural native LMQL, not a schema interpreter: no schema is loaded by this program, and no runtime custom matcher, filler or validator exists.

CPU evidence: pinned upstream compilation passed. A tiny-random-Qwen fixture retained every original native constraint and intersected each selected variable with a singleton route pattern. Its generated record, including the required body/political fields and a route, passed the original independent jsonschema validator. Native scalar derivatives were checked at every prefix for path/GUID final-newline cases, nullable strings, signed integer cases and every app/locale/update enum. The native engine dropped bare `zh` from an unfactored three-way locale alternative; the checked constant factors this as `zh(-(hk|tw))?` and preserves all three values.

Remaining audit: broader optional-field/attachment/image/tag fixtures must pass before freezing this representation. These finite checks establish neither exhaustive equivalence nor generated accuracy on the study model. No GPU was used.

Native query composition now uses ordinary async SDK calls with the complete current prefix, identical model, output writer and max_len propagated to each child. This avoids the reproduced upstream inline-macro nesting path; no native algorithm was patched. The positive CPU fixture passed again after this migration.
