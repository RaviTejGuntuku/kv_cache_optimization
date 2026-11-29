# Slow compilation audit

Read-only source/profile audit. No compiler implementation changes and no broad corpus resweep. `inventory.py` reconstructs the exact fourteen-source queue from the old incomplete measurements, sorts by source size as the original driver did, and traverses **schema positions only**. A data property named `pattern` is not counted as a regex assertion.

## Queue before this audit

Seven sources had completed successfully; one was manually interrupted under memory pressure, and six were never started. The interrupted case is unresolved, not rejected or unsatisfiable.

| Source | Previous status | Source size | Schema nodes | Pattern occurrences / distinct pattern+length domains |
|---|---|---:|---:|---:|
| JSONSchemaBench Github_hard/o62065 | Interrupted at ~19min / 6.2GB footprint | 2,897 bytes | 34 | 7 / 4 |
| SchemaBench BSI-Bund_secvisogram_metadataSchema.json | Unstarted | 4,244 bytes | 20 | 2 / 2 |
| SchemaBench flag-schema.json | Unstarted | 7,513 bytes | 88 | 0 / 0 |
| JSONSchemaBench Github_ultra/o21137 | Unstarted | 18,976 bytes | 187 | 13 / 6 |
| JSONSchemaBench Github_ultra/o21135 | Unstarted | 22,281 bytes | 220 | 11 / 6 |
| JSONSchemaBench Kubernetes/kb_1161_Normalized | Unstarted | 938,085 bytes | 4,159 | 0 / 0 |
| JSONSchemaBench JsonSchemaStore/cloudformation | Unstarted | 3,005,275 bytes | 46,750 | 2,233 / 2 |

Sizes are `len(json.dumps(schema))`, matching the selection driver's ordering. Identity hashes and source locators are in `inventory.json`. Counts do not imply support: unstarted schemas have no new acceptance result.

## What the saved profiles actually establish

- `../20261126_gpu_checkpoint/verification/schema62065_cpu_sample.txt`: all 839 sampled stacks end in GC marking at a `Regular_language` allocation site. Physical footprint 6.2GB. This establishes severe allocation/retention pressure, but does **not** identify the exact automaton stage from the collapsed/tail-called stack.
- `../20261126_gpu_checkpoint/verification/email_pattern_cpu_sample.txt`: 7.3GB footprint; sampled hotspots include GC sweeping, structural equality, hash-table operations, and NFA closure/list traversal. This source (`Github_easy/o21456`) eventually compiled in 819.16s. Successful compilation is not evidence that its cold cost is acceptable.
- Both profiles were already taken after the full-key hash fix. Repeating that fix is not the next step.

The tiny o62065 schema contains standard bounded word-count patterns, e.g. `^(?:\\S+\\s+){0,49}\\S+$` with `maxLength:500`. Its 100-character pattern repeats three times and 200-character pattern twice. The two ultra schemas reuse the same family. This is a constructor cost problem on small source inputs, not evidence of unsatisfiability.

## Concrete next fixes, in order

1. **Share immutable compiled scalar domains across recursive lowering states.** `recursive_compile.ml:99` memoizes plans by `(target, remaining)` but each `Lower.compile` call creates a fresh `numeric_domains` table (`lower.ml`, final `compile` function). A reference that does not consume recursion budget can still be rebuilt at many remaining-depth values. `flag-schema` contains recursive `ScheduledStep` plus repeated numeric domains; its live sample below reaches regular-language hash/GC operations despite containing no regex assertions. This makes cross-state scalar-domain memoization a narrow, semantics-preserving candidate. Instrument cache misses, then compare the unchanged source and artifact language. Do not claim the speedup until measured.

2. **Memoize repeated regex domains within a compilation.** The key must include exact pattern, min/max decoded lengths, and any constructor profile affecting the language. Cloudformation contains 2,233 pattern occurrences but only two distinct pattern/length triples; the word-count sources also repeat domains. This complements whole-schema caching and helps the first cold compile. Existing `lower.ml` invokes `Regular_language.compile` directly rather than through a shared regex-domain cache.

3. **Profile and reduce the first unique regex-domain construction.** In `regular_language.ml`, `compile` performs `constrain_length -> wire_dfa -> maximum_bytes -> minimize_acyclic`. `wire_dfa` copies each category's byte automaton into a fresh NFA per decoded-state transition and then determinizes the resulting NFA. Hypothesis: this intermediate graph dominates bounded Unicode word patterns. First add per-stage timing/state-count metrics on an extracted scalar domain. A small next experiment is pruning/minimizing the finite decoded DFA **before** byte-wire expansion; it preserves the language but its benefit is currently unmeasured. Do not impose a state cap or weaken Unicode/length constraints to manufacture acceptance.

Do not rerun the full 6GB o62065 workload while other CPU verification is active. Start future constructor profiling with a smaller explicitly labeled scalar diagnostic and scale its bounds one at a time. The production benchmark source remains unchanged.

## This audit's single smoke recheck

`flag-schema.json` is copied unchanged from the cached benchmark. It is the only new compiler run started by this audit. Command: `/usr/bin/time -l implementation/_build/default/compiler/compile.exe flag-schema.json 8192 '{"significant_digits":16,"min_order":-12,"max_order":12}'`. The existing default recursion allowance is 128. No automatic timeout or memory-limit rejection is used. `flag-cpu-sample.txt` is a one-second live sample, taken at approximately 25–40s; native RSS observed during early execution was roughly 50–175MB. Timing includes artifact serialization and file output; it is not an isolated parser-stage measurement. Final outcome is recorded separately when the run completes.


### Completed smoke result and concrete artifact finding

**flag-schema compiled in 148.12 seconds** (97.70s user, 10.45s system). Maximum RSS was 1,007,681,536 bytes and peak physical footprint was 2,305,624,152 bytes. Early samples understated the eventual memory high-water mark; no second heavy run was launched. This changes the slow queue to eight completed, one previously interrupted, and five still unstarted. It does not establish runtime success.

The final artifact is **56,447,362 bytes**, with 256 procedures and **1,156 identical `number_dfa` payloads**, each 47,974 bytes. All have the same canonical hash. Their repeated serialized payload alone is about **98% of the artifact**. This is direct evidence for a concrete follow-up: intern immutable numeric domains once and serialize a domain table plus references, keeping request state separate. Sharing a compiler-level numeric cache addresses reconstruction work; sharing serialized payloads addresses emission, artifact transfer, and runtime loading. These are distinct optimizations. They need coordinated OCaml/C++ changes, so neither is implemented in this read-only tranche.

`flag-result.json` records hashes, limits, timing, memory and payload counts. `flag-raw.json.gz` losslessly preserves the complete artifact; decompressed bytes were verified against the original before removing the uncompressed duplicate. No source mutation, constructor limit change, or benchmark reduction produced this acceptance.


## Follow-up implementation: compilation-local numeric-domain cache

Authorized follow-up commit `97c7c317` changes only numeric preparation reuse across recursive `Lower.compile` calls. The opaque cache is keyed by integer wire mode, optional numeric profile, integer flag, and exact constraints. It is created once per recursive schema compilation; the profile-free controller feasibility fallback retains a separate fresh cache. No global cache, artifact-format change, runtime change, or scope expansion is introduced.

| Same unchanged flag-schema | Before | After |
|---|---:|---:|
| Wall time | 148.12 s | **8.97 s** |
| User + system CPU time | 108.15 s | **6.55 s** |
| Maximum RSS | 1,007,681,536 B | 845,430,784 B |
| Peak physical footprint | 2,305,624,152 B | 2,249,738,256 B |
| Serialized output | 56,447,362 B | 56,447,362 B |

**The entire output is byte-for-byte identical**, SHA-256 `278e4f2aed049856f4586d8ccaa21a08df639ca6748a62bcd0cce6de2e49c672`. Wall-clock speedup is ~16.5× for these single observations; shared host load means this is not a repeated statistical benchmark. Artifact serialization still duplicates scalar payloads and retains a large memory peak; a domain-table representation remains a separate compiler/runtime optimization.

`numeric-cache-comparison.json` records both compiler hashes and measurements. `flag-shared-time.txt` is the new raw timing record. The duplicate uncompressed after-output was removed only after equality verification; the shared gzip artifact preserves both byte-identical outputs. Native regression tests and compiler build passed, including cache isolation across profiles, numeric vs integer constraints, mathematical vs digit-only integer wire modes, and profiled vs profile-free constructors.
