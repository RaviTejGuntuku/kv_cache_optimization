# Task10 independent audit — Azure IoT Edge deployment

Original: `experiments/specs/20261108__schema_stress_24/schemas/benchmark-stress-10.schema.json`, Draft04. Audited source: `benchmark-stress-10.lmql`, its `.patterns.json`, and `benchmarking/grammar_headroom/manual_lmql_case10.py`. The independent audit made no edits to those files.

| Formal assertion | Authored encoding reviewed |
|---|---|
| Closed root, required modulesContent | Literal scaffold and final check10 |
| Required edgeAgent/edgeHub wrappers and closed properties.desired wrappers | Literal known-key scaffold and check10 closed-record guards |
| Agent desired schemaVersion/runtime/systemModules/modules | Literal required scaffold; schemaVersion is an unrestricted native string |
| runtime docker type/settings, closed runtime/settings | Singleton docker literal; typed native object hole and runtime_settings10 |
| Optional registry credentials with patterned names, closed credential records | Completed-value key-pattern/type/required-field checks |
| System modules have different required/optional properties | module_record10('agent'/'hub') plus module10 exact closed-property checks |
| Module docker singleton, status/restart enums | Const-equivalent docker literal and native finite REGEX preserving all enum choices |
| Required image plus arbitrary valid createOptions-numbered keys | Native image string and open tail; settings10 restricts all other keys by the original pattern and string type |
| contentMediaType on createOptions | Annotation only: invalid JSON content inside a string remains legal |
| Environment patterned names, closed value objects, number/string/boolean values | env10 matches exact patterns, required value, closed wrapper and original type union |
| imagePullPolicy optional enum | module10 |
| startupOrder integer0–4294967295, hub/user only | Draft04 parsed-int-only guard; rejects bool and float1.0 |
| User modules patterned names and optional version | modules10 and module10('user') |
| Hub desired closed schemaVersion/routes/optional store-and-forward | hub10 / final check10 |
| Route-name pattern and string/object anyOf | routes10 selects the two disjoint JSON types and enforces their exact contents |
| Route expression ^.+$ | Python search on decoded string; nonempty body, optional final newline retained |
| Route priority0–9 and TTL0–4294967295 | Draft04 integer checks with exact bounds |
| Store-and-forward TTL | Draft04 integer only; negative values remain legal because no bounds are asserted |
| Extra named module desired configuration | Name pattern, closed properties.desired wrapper, unrestricted desired object contents |

Root structure, fixed singleton values, native JSON syntax/types and selected scalar enums are prefix constrained. Pattern-key assertions, closed-object semantic assertions, optional typed fields, bounds, and route union details use **completed-value terminal checks**, at the helper or final full-root boundary. Failures raise ManualConstraintDeadEnd, count as failed attempts, and do not trigger retries or repairs. Final root validation is hand-authored; no jsonschema/schema interpreter is called in generation.

Canonical known-key order and shared JSON serialization preserve permitted decoded values. Versions/images are not frozen to examples. Optional env, imagePullPolicy, startupOrder, version, createOptions, runtime settings, store-and-forward, user modules and custom desired trees remain available through native object tails/objects. Closed containers do not acquire unasked-for extras. All SDK child calls carry the current complete prefix, the same model, output writer and token budget; the original schema/reasoning context remains intact.

The original validator and check10 agreed on61 positive/negative fixtures, including final-newline key matching, env null/array/object rejection, registry whitespace/name distinctions, invalid createOptions media contents, custom desired extras, route union cases, all numeric boundary cases, booleans, integral floats, and negative store-and-forward TTL. Native status/restart alternatives passed upstream derivative checks at every tested prefix. These tests use the original schema without FormatChecker and never pass evaluator gold examples into generation.

`test_manual_lmql_case10.py` also exercises the actual upstream native root program through small random Qwen3 CPU weights. Test-only constants choose known image/version/status/restart values, generic object holes are empty, and object tails close immediately. The root scaffold and completed-value guards remain active. Both module→settings→tail call chains execute, and the result is independently parsed and checked against the complete original schema. The saved study source/constants are untouched by these in-memory fixture choices. This is an integration/control-flow test, not an accuracy or performance result.

Finite probes do not prove all model paths. Broader nonempty optional-object native fixtures can strengthen the audit; no deliberate formal assertion omission was found in the reviewed program/checker. No GPU used.
