# Task 40 — handwritten LMQL root with completed-config checks

Original: `../../../20261108__schema_stress_24/schemas/benchmark-stress-40.schema.json`.

Native LMQL supplies the required input/engine/output root keys. Each config uses the upstream unbounded JSON syntax query, followed by explicit case-specific Python assertions in `benchmarking/grammar_headroom/manual_lmql_case40.py`. No original schema, generic schema interpreter, custom mask or repair engine runs during generation.

| Requirement | Enforcement |
|---|---|
| Required/open root; optional general | Literal required scaffold and native known-key exclusions; all optional general data and arbitrary root extras retained |
| Exact input/output/model/embedding/SBOM oneOf | Completed configs are checked against each separately handwritten branch; exactly one must match |
| Optional _type assertions | Const checked only when present. Informal discriminators/defaults do not make _type required or forbid legal open extras |
| Service/model properties and nullable fields | Branch-specific checks preserve all optional model parameters, nullable strings/numbers/integers, and open config members |
| General exclusive/inclusive integer bounds | Exact ordinary checks, excluding booleans and accepting integral JSON numbers |
| Manual scan/image/package/source-document trees | Every required member, item type, minItems and minLength assertion explicitly checked; arrays and extras remain unbounded |
| Nonasserting annotations | Descriptions/defaults/discriminator/format metadata do not add constraints |

**Semantic checks occur after each generated config, not through prefix masks.** `ManualConstraintDeadEnd` terminates the first attempt on any violation. It never retries, repairs or rewrites a value. This retains all legal data, including overlap-sensitive objects without _type and objects that disqualify another branch through an invalid extra property that the selected branch does not constrain. JSON property order/whitespace/escaping are canonical only.

Native compilation passed. The handwritten checks agree with the original independent oracle on 39 targeted configs covering every provider family, ambiguous omitted discriminators, extra fields that exclude another branch, nullable fields, positive bounds and bool/integer separation. CPU native rejection checks verify first-attempt termination and raw partial output. Generated success on the study model remains unknown, and this representation must be presented as terminal-check LMQL rather than full prefix enforcement.

A positive complete-program CPU fixture also passed the original independent oracle. The top-level saved program and semantic checks were retained; an in-memory test copy of the stock JSON primitive intersected its existing native REGEX variables with singleton routes from manually constructed minimal field fixtures. The native syntax stack and key exclusions were unchanged. These fixtures are excluded from study prompts/results and do not replace the saved variable choices.
