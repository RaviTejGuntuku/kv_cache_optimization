# Compilation-local string-domain preparation reuse

Commit `e6d20fc5` adds an opaque success-only regex cache to lowering, shared across recursive lowering calls within one schema compilation. Its complete key is the exact pattern string, decoded minimum length, and optional decoded maximum length: the inputs to `Regular_language.compile`. Numeric profile, tokenizer, runtime byte budget, and schema path are not inputs to this constructor. Calls from finite-literal validation and object-disjointness helpers remain unchanged; this is not a global cache.

Inspection confirmed `exclude_strings`, `partition`, and minimization build new automata rather than mutating prepared inputs. Native tests exercise pattern/minimum/maximum key separation, repeated preparation identity, partition/exclusion nonmutation, and call-site error paths. Native OCaml suite and compiler build pass. No artifact format, runtime, supported language, or policy change is introduced.

The old/new small recursive repeated-pattern fixture emits **byte-identical 26,697-byte output**. `fixture-comparison.json` contains both compiler hashes and the output hash.

The unchanged whole CloudFormation schema now returns a compiler result in **7.28 seconds** (previous whole-source observation was interrupted at346.22s, so it is not a completed baseline timing). Peak RSS877,871,104 bytes; physical footprint1,324,598,616 bytes. It is **not accepted yet**: `UNSUPPORTED_COMBINATION` at `/properties/Transform`.

Source inspection identifies an implementation normalization gap, not genuine overlapping choices:

```json
{"oneOf":[{"type":["string"]},{"type":"array","items":{"type":"string"}}]}
```

The singleton type array is decoded as a union, so the partition prover does not recognize the disjoint string/array branches. Old and new compilers return the identical rejection for this extracted diagnostic (`transform-diagnostic-results.json`), showing the cache did not introduce the rejection. That diagnostic is not another benchmark task or coverage count. A separate type-normalization fix is needed before claiming acceptance.

This compiler postdates the frozen remote GPU build. These CPU results must not be attributed to the running GPU experiment.
