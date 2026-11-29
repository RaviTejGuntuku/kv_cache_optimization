# Six compiler-gap rechecks

The six schemas were selected from `20261126_gpu_checkpoint/combination_disposition.json`, category `implementation_gap`. Source JSON is copied unchanged from the cached benchmark loader. No model/GPU generation is included.

Final evidence: `complete_rechecks.jsonl`, compiler SHA-256 `f41bb5fe54376498609f02c76345d33c02bbd4536a326fa5cab4e842d2f81375`. Each original schema was compiled with an 8,192-byte document limit, numeric profile `{significant_digits:16,min_order:-12,max_order:12}`, and the existing default 128 recursive-call allowance. No observation timeout was imposed. Timings are local wall-clock observations under concurrent development load, not a performance benchmark.

| Original schema | Final outcome | Explanation |
|---|---|---|
| mdonigian eval-240 | Compiled | Vacuous conditional; both outcomes add no assertions and evaluated property keys are already covered by unconditional properties |
| mdonigian eval-242 | Compiled | Same language-preserving conditional simplification |
| mdonigian eval-246 | Compiled | Same language-preserving conditional simplification |
| mdonigian eval-315 | Rejected | First blocker remains nested conditional-consequence intersection. Independently, its inner arrival_time controller has an infinite string/null domain, outside the selected finite-controller policy. Fixing the first intersection blocker alone would not make this whole schema supported |
| SchemaBench Complex lucide-icons_lucide_icon.schema.json | Rejected at a later blocker | Standard vocabulary declaration now accepted; uniqueItems over aliases admits open object records, which the canonical-record constructor does not support |
| SchemaBench Escape 335 | Compiled (49.15 s) | additionalProperties:true contributes no assertion to an anyOf sibling. Lowering now accepts it while preserving the AST's evaluated-property annotation for enclosing closure analysis |

`eval-315-inner-controller-diagnostic.json` is explicitly an extracted diagnostic variant, not an original benchmark or an additional acceptance/rejection count. Its result is `Controller must be finite`.

Native OCaml regression suite and compiler build passed after the final change (`opam exec --switch=default -- dune runtest --root implementation` and `dune build --root implementation compiler/compile.exe`). Added tests cover preservation of real conditional constraints and evaluated-key annotations, vocabulary declaration types/required unsupported vocabularies, and rejection of restrictive additional-property siblings by the direct choice-lowering path.

Earlier `rechecks.jsonl` covers the first three conditional fixes; `final_rechecks.jsonl` is an intermediate compiler checkpoint before the last choice-lowering change. Use **complete_rechecks.jsonl** for final outcomes. The compiler changes do not introduce new policy exceptions for interacting conditionals or arbitrary uniqueness.
