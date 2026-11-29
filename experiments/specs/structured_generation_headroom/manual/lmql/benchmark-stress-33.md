# Task 33 — handwritten native LMQL

Original: `../../../20261108__schema_stress_24/schemas/benchmark-stress-33.schema.json`.

| Formal requirement | Encoding |
|---|---|
| Closed publishing root and details | Literal required scaffold; native choice among every remaining optional field |
| subscription_list_title_prefix string/object oneOf | Native model-selected disjoint type branches; object allows many/plural/singular strings and arbitrary extra values |
| facet_name string/object oneOf | Both disjoint branches; object constrains plural/singular while remaining open |
| email_filter_by string/null oneOf | Disjoint scalar regex alternatives |
| Facet and choice records | Required keys supplied; all optional typed fields and unlimited open extras preserved |
| option_lookup patternProperties | Native canonical property-name choices; Python `re.search` on the decoded chosen key selects a string array for matching keys, arbitrary native JSON otherwise |
| Arrays and optional fields | Empty arrays allowed except routes (one or more); no length or nesting cap |
| Paths, GUIDs, enums and nullable fields | Handwritten external regex constants; patterns retain allowed trailing newline |
| Redirects | Native arbitrary-JSON array; `additionalItems:false` has no effect with a single schema-valued items declaration |
| `_uniqueItems`, formats and descriptions | Nonasserting under the experiment's validator policy |

The program uses explicit case-specific native queries and control flow. It neither loads the schema nor calls jsonschema at generation time. Required-key order, whitespace and key escape spellings are canonical; all allowed decoded values and open-field possibilities are retained by the authored branches. The shared native JSON primitive provides unbounded extras and excludes duplicate canonical keys.

CPU evidence: native compilation passed. An actual tiny-random-Qwen fixture kept the saved constraints and intersected route choices with singleton patterns; the result validated under the original schema. It exercised a string subscription prefix, all required root fields and one route. Native scalar derivatives were checked at every prefix for path/GUID final-newline cases, nullable strings, integers, and every app/locale/update enum. Locale's bare `zh` required factoring its three-way native regex alternative.

Remaining audit: object label branches, facet/choice extras, option_lookup matching/nonmatching keys and broader optional-field fixtures still need execution before this program is frozen. This is unfinished verification, not a claim of library noncoverage. No GPU was used.

Native query composition now uses ordinary async SDK calls with the complete current prefix, identical model, output writer and max_len propagated to each child. This avoids the reproduced upstream inline-macro nesting path; no native algorithm was patched. The positive CPU fixture passed again after this migration.
