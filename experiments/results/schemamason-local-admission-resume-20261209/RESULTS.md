# Local admission repair results — December 9, 2026

Code checkpoint: `67c3c4e1c`. No GPU launched or restarted for this repair.

| Actual pinned tokenizer | Admitted / 60 | Context refusals | Preparation/AOT refusals | Unexpected errors |
|---|---:|---:|---:|---:|
| Qwen3-8B | 15 | 38 | 7 | 0 |
| Qwen3-4B | 15 | 38 | 7 | 0 |

Previous per-hole profile admitted 13/60 per model. Both retain all 13 and recover
T03 and M-eval-446. This is a partial admission improvement, not resolution of all
conservative refusals. There are still 45 refusals per model. Preparation/AOT
refusals are not runtime failures and are not successful completions.

Configuration: actual pinned Qwen vocabularies/tokenizers, 40,960-token context,
8-token headroom, 512-token default hole cap including EOS, 128-token declared
scalar and 32-token numeric caps, now also assigned to bounded concrete array
indices. Model revisions and full per-task maps/certificates are in cpu-final.
No model weights, prompts, schemas, source inputs, or GPU baseline results changed.
The cap profile is an explicit configuration change; new model semantic accuracy
has not been measured. Historical raw GPU results remain unchanged.

Validation:

- All 120 preparation/admission checks completed; no unexpected exceptions.
- 70 regression tests passed (regressions.log).
- Eight adversarial runs passed: two newly admitted tasks × two Qwen tokenizers ×
  EOS-resistant and seed-0 random-preference selectors. Every run terminated with
  schema-valid output; all 190 holes ended in EOS within their individual token
  allowances and the certified context limit. These selectors do not measure LLM
  semantic accuracy or GPU latency and do not constitute a formal proof.
- Native deployment now forces a clean rebuild and a token-budget regression gate
  before model loading. The stale-binary diagnosis is documented separately.

Files:

- `cpu-final/<model>/<task>.json`: final admission certificates and configurations.
- `stress-final/<model>/*.json`: full adversarial output and per-hole traces (local).
- `admission-summary.json`, `stress-summary.json`: compact shareable evidence.
- `SHA256SUMS`: hashes of all 128 final raw CPU records.
- `cpu`, `cpu-v2`, `stress`: intermediate/interrupted diagnostics, not final data.

Root-cause explanation: [bounded-array repair](../../../docs/optimization/BOUNDED_ARRAY_CONTEXT_ADMISSION.md)
and [stale native deployment](../../../docs/optimization/PER_HOLE_NATIVE_DEPLOYMENT_BUG.md).

The remaining overconservatism is concentrated in open-object execution paths and
nested choices. Fully static framed tokenization remains all-or-nothing when
menus introduce acknowledgments. A next repair must bound those reachable states
and framed prompts without pruning schema alternatives or altering the question
sequence. Broader project correctness gates remain 3/7; this local repair does not
close the overall project.

Experiment pods rt6slyqmjwdsl3 and 7y0m7my24649mc were confirmed EXITED at 14:36
Central on December 9 and were not restarted. Retained storage still exists.
