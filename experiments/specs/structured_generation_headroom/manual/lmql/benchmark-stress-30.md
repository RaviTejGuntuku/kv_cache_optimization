# Task 30 — handwritten native LMQL with terminal checks

Original: `../../../20261108__schema_stress_24/schemas/benchmark-stress-30.schema.json`. No runtime schema interpreter, schema translator or gold instance is used.

| Requirement | Encoding / enforcement point |
|---|---|
| Required root cacheManagers and nonempty manager/handle arrays | Literal scaffold, native structural choices and unbounded loops |
| Every optional manager field and open root/handle extras | Explicit native dispatch, canonical-key duplicate exclusions, arbitrary native JSON for extras |
| Closed backplane/logger/serializer alternatives | Native branch choice and exact closed property sets; unknown type strings retain empty values when permitted |
| Known handles | All seven knownType strings remain choices. The three remote types require nonempty key; the four local types leave key unrestricted if present |
| Exact open-handle oneOf | A completed whole-handle check counts all three actual branch matches. This preserves a local known handle with a nonempty custom type and invalid key, which fails the unknown branch because of that key |
| expirationTimeout | Native nonempty JSON string, then the original decoded-string pattern checked in ordinary program control flow; failure terminates the first attempt |
| Redis anyOf and impossible host | Without FormatChecker every format-only host alternative matches every string, so host oneOf matches three branches and has no instances. redisConfiguration requires a nonempty endpoint array with required host, hence is impossible. All redisConnectionString data remain selectable |
| Bounds/enums and nonstandard annotations | Native nonnegative decimal regex and all enum values; `_uniqueItems`, descriptions/defaults/formats add no assertions |

The two terminal checks raise `ManualConstraintDeadEnd` with the keyword and indexed instance path. They do not repair, retry or regenerate. This case is **not prefix enforcement of every assertion**: a bad expiration or overlapping handle ends the first measured attempt as `constraint_failure`. The saved source retains every legal value, optional field and open-extra possibility. Canonical whitespace, required-key order and key spellings change JSON serialization only.

Native compilation passed. An actual tiny-random-Qwen CPU fixture retained native constraints while intersecting route choices with singleton patterns; it emitted one manager and a Dictionary handle and validated against the original oracle. Direct native async SDK calls propagate the full prompt, model, output writer and max_len; inserted structure and all model work remain accounted. Independent completed-value/oracle probes agree on 60 cases covering Unicode digits/final newline in expiration, exact overlapping handle alternatives and the impossible host. More optional/open/remote-handle runtime fixtures are still needed before freezing.
