# Named and required keys in disjoint pattern dictionaries

The typed dictionary plan now contains key/value domains plus required-key/domain references. Named keys use singleton languages; pattern languages remain disjoint; the additional-key language excludes both named keys and all patterns. Source-level named/pattern overlap still rejects, including when one value domain is impossible.

A required name selects its applicable domain AOT. Forbidden required names report UNSATISFIABLE_SCHEMA; a domain removed by generation limits reports NO_INSTANCE_WITHIN_LIMITS. Required key names are emitted deterministically. Before each required value, the native runtime reserves the minimum cost of all remaining required entries, including separators. Optional entries then use the existing DFA masks and duplicate-key exclusion set. Required keys are already excluded from those choices.

Artifact version32 makes this new required-key behavior explicit: an older version31-only runtime must reject the new artifact rather than silently omit required entries. The updated runtime reads version31 and32 and validates required domain indices, accepted key languages, duplicate required names and minimum output cost.

Focused tests exercise named, patterned and additional required keys; optional keys; forbidden values; key overlap; exact byte boundaries; and corrupted artifact rejection. The original Content Queue schema now compiles unchanged. No runtime solver or retry path was added. Property counts now use the version33 capacity construction in counted_dictionary_generation.md. Mixed property-name filtering is now implemented as described below.


## Evidence at this checkpoint

- Original headroom44: 31/44 compile, including Content Queue; 16/29 schemas with historical constrained-decoder failures compile. The saved audit records the compiler hash and unchanged source hashes.
- Content Queue probes exercise all four required credential fields plus an additional field. Missing credentials and too-short credential values are rejected. These use a scripted provider, not learned generation.
- Current PII exclusivity replay retains both valid alternatives and excludes both/neither. XGrammar 0.2.8 in both tested order modes accepts the invalid probes through EOS; strict llguidance 1.9.1 rejects construction. This is enforcement evidence, not a model failure-rate measurement.
- Native sanitizer checks passed 15 dictionary/conditional tests. Focused regression passed 22 tests, including required-key numeric-profile classification.
- The first full regression found six handoff-order failures introduced by deterministic conditional intersection. Commit dd9dc4cc preserves source field order; all six then passed. The complete rerun passed 451 tests in 349.5 seconds (full_regression.log).


## Mixed property-name filtering

`propertyNames` now intersects named, patterned and additional-key languages AOT. The typed key-filter result distinguishes an empty language from representation limits. Required names are checked against the predicate before applying limits; forbidden names report unsatisfiability, while names excluded only by the configured output representation report insufficient limits. Source overlap is checked before filtering, so this extension does not relax that policy.

Value constructors are built only for reachable key domains. Additional keys still exclude all source patterns and declared names, including forbidden ones. Prompt metadata describes the same intersection as the mask. No runtime changes or retries are needed. Twenty property-name/dictionary tests passed, covering required names, Unicode, budgets, finite key exhaustion and unreachable values.
