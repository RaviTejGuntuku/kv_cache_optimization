# Task 29 — handwritten native LMQL

Source: `../../../20261108__schema_stress_24/schemas/benchmark-stress-29.schema.json` (the frozen source directory is a sibling of `structured_generation_headroom`). No schema translator or gold instance is used.

| Original assertion | Native encoding |
|---|---|
| Required closed root, virtualServer and backend records | Literal keys/braces; required service name and port; optional health monitor array |
| Integer ports [1,65535], monitor seconds [1,86400] | Handwritten bounded decimal regex constants; canonical integer serialization |
| Nonempty strings | JSON string regex with one or more decoded character/escape units |
| Frontend exact oneOf | Both closed alternatives remain selectable. Required iapp keys are forbidden by the VS branch and required virtualAddress is forbidden by iapp, so the alternatives are disjoint |
| Column exact oneOf | Closed records with either value or kind; kind retains both IPAddress and Port; closed property sets make branches disjoint |
| Pattern-key dictionaries | Native key regex, distinct canonical keys through upstream negative membership; final newline retained because Python's `$` accepts it |
| Optional fields, empty arrays/maps, unlimited rows/columns | Native structural choices and loops; no item/depth cap |
| bindAddr format-only anyOf | Unconstrained native JSON primitive; formats are annotations without FormatChecker, so all JSON types are allowed |

Canonicalization fixes required-key order, optional property spellings and JSON number spellings. Optional fields retain arbitrary ordering. Patterned keys use literal ASCII plus optional escaped final newline; other strings retain the ordinary JSON escape grammar. These choices preserve decoded JSON data. Shared arbitrary-JSON values use its documented canonical escaping, unlimited nesting and duplicate-key exclusions.

Evidence: pinned upstream compiler accepted the source. Native scalar derivative probes cover boundary values and every prefix of all frontend balance/protocol enum values. A tiny-random-Qwen CPU fixture exercised the actual native query and preserved its saved constraints while adding singleton route constraints; the result validates against the original jsonschema oracle and contains empty options/variables/columns. This is transport/control-flow evidence, not measured model accuracy. Other array/map/optional branches still need targeted CPU fixtures before the representation is frozen.

Native hazards found and addressed: overlapping short decimal alternatives dropped valid one-digit continuations; their first alternatives were factored. Passing dictionaries into inline subqueries crashes the upstream follow-map; per-case native subqueries instead receive immutable tuples and rebuild local dictionaries. Key exclusion lists are computed before the `where` clause because this compiler mistakes comprehension-bound names in constraints for external inputs. No upstream engine patch or output repair is used.

Native query composition now uses ordinary async SDK calls with the complete current prefix, identical model, output writer and max_len propagated to each child. This avoids the reproduced upstream inline-macro nesting path; no native algorithm was patched. The positive CPU fixture passed again after this migration.
