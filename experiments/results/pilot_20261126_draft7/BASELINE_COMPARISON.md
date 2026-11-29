# Same-policy original-suite conformance comparison

The 24 original tasks comprise 19 generation targets and five compiler-contract
error cases. Raw results were synced to the Mac before independent analysis.

| System | Schema-valid generation | Invalid completed documents | No document |
|---|---:|---:|---:|
| Our frozen v21 compiler/runtime | 19/19 | 0 | 0 |
| Plain decoding | 19/19 | 0 | 0 |
| XGrammar 0.2.8, fixed order | 19/19 | 0 | 0 |
| XGrammar 0.2.8, any order | 19/19 | 0 | 0 |
| llguidance 1.9.1, strict | 11/19 | 0 | 8 |

llguidance rejected T04 (`oneOf`); T05, T08, T09 (`uniqueItems`);
and T06, T07, T12, T13 (`if`/`then`/`else`). Coercing `oneOf` to
`anyOf` was disabled because it changes schema semantics.

Our five expected errors matched our contract. Baselines are not expected to
use our error codes or reject every schema outside our selected subset; these
five cases are not counted as generation wins against them.

All runs use Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218,
greedy decoding, reasoning off, 2,048 generated tokens, original schemas/tasks,
conformance-only prompts and zero generation retries. Semantic rubric failures
are reported separately and do not turn valid documents into conformance failures.
Formats follow the manifest's annotation policy.

This selected development suite establishes no observed generation advantage
over plain decoding or XGrammar. Passing outputs also do not prove that their
compiled languages enforce every constraint. Separate adversarial mask probes
and completion-budget stress tests address those questions. Some baseline rows
overlapped CPU staging work, so these timings cannot establish serving efficiency.

Evidence: `baselines-conformance.json`, `baselines-conformance-analysis.json`,
`baseline-pilot-pinned.log`; ours: `full-conformance.json` and
`full-conformance-analysis.json`. The newer v24 GPU rerun is separate.
