# Task42 — media records

Source: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-42.schema.json`, Draft07. The program explicitly supplies root name/items and typed per-record scaffolds. `manual_lmql_case42.py` contains handwritten native string/record programs; no schema is interpreted at runtime.

| Requirement | Native encoding |
|---|---|
| Root name length1–50 and decoded nonwhitespace pattern | Per-canonical-character program counts decoded Unicode; only legal endings allowed |
| Lone newline allowed by ^$ | Retained explicitly, even though other whitespace-only strings fail |
| Last available name/title position | Forces nonwhitespace if no earlier legal content; no repair/retry |
| Nonempty items and four discriminator values | Array first item mandatory; finite type REGEX |
| MOVIE/TVSHOW/EPISODE required title | Nonwhitespace decoded string with length1–100 |
| SEASON/EPISODE index>=1 and parent id | Canonical positive integer and unrestricted-length nonwhitespace string |
| Nullable optional strings, arrays and objects | Model null/nonnull choice and matching typed state |
| Type-dependent property constraints | Only properties asserted by the selected type are typed; other keys remain open extras |
| tags/genres/cast/country-list string uniqueness | Canonical strings compared after each completed value; duplicate is terminal constraint_failure |
| License start/end/countries presence-anyOf | Model selects first required-present key, remaining keys optional/open |
| License country strings and uniqueness | Native anchored uppercase two-letter pattern, optional final escaped newline; native seen-value exclusion |
| Video profile dependency | Closing brace unavailable while profile present and source absent |
| Trailers/localizations | Required source/language_tag scaffolds, optional profile/open extras |
| Image filename pattern | Canonical character generation; ordinary handwritten decoded-pattern state permits ending only after actual regex match; optional final newline retained |
| Image extension dot | Remains wildcard: ajpg is legal |
| Root/data description and all formats | Description nullable strings retained; formats nonasserting |
| Every object open | Unknown keys use shared arbitrary native JSON query |

No opaque callback constraint, custom mask engine, schema compiler, output repair or retry is used. Ordinary Python body control chooses among native REGEX unit sets, matching the allowed decoded character/string states. The initial whole-image wildcard/suffix regex lost a valid continuation in upstream derivatives; the saved program uses the native character program instead of patching that algorithm.

Canonical property order, whitespace and string/key spellings retain allowed decoded values. Native string length counts surrogate pairs as one decoded character and permits unpaired surrogates. Arrays and open JSON extras have no authored maximum length/depth. General string-array uniqueness now uses **completed-value terminal enforcement** under direct SDK calls; this is not claimed as prefix masking. Failure preserves raw partial and counts as a failed attempt.

CPU evidence: all four discriminator data shapes passed the original validator through actual tiny-random-Qwen native execution. LF-only name and a50-character name whose first nonwhitespace is last passed. The canonical nonwhitespace BMP alphabet agrees with Python isspace on all65,536 code units; country positive/negative native regex probes and derivative continuations passed. Broader optional, uniqueness, dependency and image-path native fixtures remain useful before freezing coverage. No GPU or generated-accuracy measurement.
