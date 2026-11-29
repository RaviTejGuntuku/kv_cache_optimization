# Thirty-task GPU comparison — 26 November 2026

Ours completed all **25 generation tasks with schema-valid JSON** and returned all **five expected compiler errors**. Unconstrained decoding and XGrammar any-order also completed all 25. This run does not establish superiority over either of those configurations.

| System | Valid / 25 | Invalid completed JSON | No completed document |
|---|---:|---:|---:|
| Ours | 25 | 0 | 0 |
| Unconstrained | 25 | 0 | 0 |
| XGrammar fixed order | 24 | 0 | 1 |
| XGrammar any order | 25 | 0 | 0 |
| llguidance strict | 12 | 0 | 13 |
| JSONformer (capped) | 5 | 0 | 20 |

## Separating examples

| Task | Observation | Interpretation |
|---|---|---|
| D13: builder progress | Ours passes; llguidance consumes 2,048 tokens without finishing. Plain and both XGrammar modes pass. | Repeated whitespace, configuration-sensitive completion failure. |
| D17: nested installation/dependency report | Ours passes (301 generated tokens); fixed-order XGrammar and llguidance exhaust 2,048 tokens. Plain and any-order XGrammar pass. | Repeated whitespace, not evidence of unbounded recursive expansion. |
| D19: STAC metadata; D12-core-fields: extracted matching-field array | Ours passes; strict llguidance rejects `contains`. | Explicit compiler coverage difference. D12 is an extracted subschema, not whole-schema coverage. |
| T02: numeric telemetry | Ours passes; JSONformer rejects `integer`. | Upstream traversal/type support limitation. |
| T04: static references and array/object choice | Ours passes; strict llguidance rejects `oneOf`; JSONformer raises missing `type`. | Compiler/traversal limitation; both XGrammar modes and plain pass. |

## Per-task conformance

✓ = valid completed document; budget = document token budget exhausted; error = no completed document (see raw error table below). Expected compiler-error tasks are excluded from this table.

| Task | Ours | Plain | XG fixed | XG any | llguidance strict | JSONformer |
|---|---|---|---|---|---|---|
| T01 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| T02 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| T03 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| T04 | ✓ | ✓ | ✓ | ✓ | error | error |
| T05 | ✓ | ✓ | ✓ | ✓ | error | error |
| T06 | ✓ | ✓ | ✓ | ✓ | error | ✓ |
| T07 | ✓ | ✓ | ✓ | ✓ | error | ✓ |
| T08 | ✓ | ✓ | ✓ | ✓ | error | ✓ |
| T09 | ✓ | ✓ | ✓ | ✓ | error | error |
| T10 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| T11 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| T12 | ✓ | ✓ | ✓ | ✓ | error | error |
| T13 | ✓ | ✓ | ✓ | ✓ | error | error |
| T14 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| T15 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| T16 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| T17 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| T18 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| T19 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| D13 | ✓ | ✓ | ✓ | ✓ | budget | error |
| D15 | ✓ | ✓ | ✓ | ✓ | ✓ | error |
| D19 | ✓ | ✓ | ✓ | ✓ | error | error |
| D17 | ✓ | ✓ | budget | ✓ | budget | error |
| D14 | ✓ | ✓ | ✓ | ✓ | error | error |
| D12-core-fields | ✓ | ✓ | ✓ | ✓ | error | error |

## Explicit failures

| System | Task(s) | Error |
|---|---|---|
| llguidance | T04 | oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf |
| llguidance | T05, T08, T09 | Unimplemented keys: ["uniqueItems"] |
| llguidance | T06, T12, T13 | Unimplemented keys: ["if", "then"] |
| llguidance | T07 | Unimplemented keys: ["else", "if", "then"] |
| llguidance | D13, D17 | TOKEN_LIMIT_EXCEEDED |
| llguidance | D19, D12-core-fields | Unimplemented keys: ["contains"] |
| xgrammar | D17 | TOKEN_LIMIT_EXCEEDED |
| llguidance | D14 | Unknown format: textarea |
| jsonformer | T02, T05, T09, T11, T12, T13, T15, T16, T18, T19 | Unsupported schema type: integer |
| jsonformer | T03, D13, D15, D19, D17, D12-core-fields | 'properties' |
| jsonformer | T04, D14 | 'type' |
| jsonformer | T14, T17 | Unsupported schema type: ['string', 'null'] |

## Expected rejection checks

| Task | Expected and observed code (ours) |
|---|---|
| T20 | UNSUPPORTED_COMBINATION |
| T21 | INVALID_SCHEMA |
| T22 | UNSUPPORTED_COMBINATION |
| T23 | UNSUPPORTED_COMBINATION |
| T24 | MISSING_DEPENDENCY |

## Configuration and limits

- Same RTX 4090, Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, greedy decoding, reasoning off, 2,048-token document budget. Compiler: 8,192 output bytes, 16 significant decimal digits, orders −12 through 12.
- XGrammar 0.2.8 (`strict_mode=False`, both key orders); llguidance 1.9.1 (`lenient=false`, `coerce_one_of=false`); JSONformer 0.12.0; Transformers 4.57.1. These are pinned configurations, not a claim about every available setting or current release.
- JSONformer scored files are `jsonformer-capped-*.json`: native prompts/traversal, numeric mask aligned to Qwen padded vocabulary, 256 tokens per string/number, native 10-item array cap. Internal numeric retries are retained and logged; the harness does not retry tasks. Other JSONformer rows are diagnostic and excluded from the scored totals.
- Earlier JSONformer attempts are retained: the initial numeric-vocabulary mismatch was an integration error; the wide-array attempt exhausted its budget on optional image records. Neither is counted as a failure in the scored configuration.
- No invalid completed documents were observed in any scored system. Unsupported-keyword warnings do not automatically count as invalid output.
- Whitespace-loop failures may be avoidable with baseline whitespace restrictions. Any-order XGrammar already avoids the fixed-order failure here. No fundamental impossibility or universal performance advantage is established.
- The 24 primary cases preserve original schemas/tasks; supplemental prompts are authored, with five unchanged whole schemas and one explicitly extracted subschema. This is development feedback, not representative or held-out benchmark coverage.
- All 91 native valid/invalid fixture probes passed on Mac and Linux. No generation task was rejected by our compiler for regex support. Broader regex implementation is not needed for this suite.
- Raw GPU artifacts were synced locally before independent revalidation. Semantic quality is secondary; serial timing is not serving throughput.
- Frozen compiler/runtime source: `41952d73`. Scored JSONformer adapter: `78092c59`; per-file hashes and actual package versions are in raw reports. Full run specification: [gpu_30_task_comparison.md](../../../docs/gpu_30_task_comparison.md).
