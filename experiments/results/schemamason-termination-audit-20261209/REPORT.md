# Termination stress and admission audit — December 9, 2026

448 admitted production-mask executions terminated with independently schema-valid JSON. No admitted execution failed, exhausted its answer/context budget, reached the observation cutoff, or returned invalid JSON. These finite tests strengthen confidence; they are not a universal proof or semantic-accuracy measurement.

## What ran

| Cohort | Valid terminations | AOT refusals | Unsupported preparation |
|---|---:|---:|---:|
| Four actual pinned tokenizers, normal model context windows | 188 | 88 | 4 |
| Mistral tokenizer, explicit diagnostic 1,000,000-token window | 64 | 9 | 0 |
| 64 generated schemas × 3 adversaries, reference byte tokenizer | 192 | 0 | 0 |
| Production-size4096-byte holes, actual Mistral tokenizer/window | 4 | 0 | 0 |

Normal-window runs use Mistral7B, Nemo, Qwen8B and Qwen14B. Four selectors prefer extension, whitespace, long tokens, or a seeded random token ranking; EOS is chosen only when every non-EOS token is blocked. The generated cohort varies ranking by seed. Features include bounded strings, Unicode/patterns, integers, decimals, mixed/string enums, lists, uniqueness, tuples, optional properties, escaped paths, maps, nested records and disjoint branches. A numeric contains fixture was structurally unsupported in each real-tokenizer preparation; the separate large-window cohort tests a supported string contains fixture instead. These are explicitly development fixtures, not benchmark accuracy tasks.

The large-window and reference-tokenizer cohorts exercise finite execution paths refused by conservative normal-window admission; they do not imply those model deployments accept a million-token context. Policy for stress fixtures: max_value_bytes64, max_items3, max_properties3, max_key_bytes8. Original failure cases retain the original4096-byte policy. All eight original context failures plus the original timeout refuse admission before model execution on all four pinned tokenizer profiles.

Every recorded successful trace was checked against question envelopes, whole-request context bounds, maximum hole count and EOS completion. The production runtime checks every hole reservation and allowed continuation. No masked-out action was selected, no output repaired and no retry used to replace an outcome. The90-second observation cutoff would be reported as incomplete failure; none fired. 77 focused admission/context/completion regressions pass.

## Admission improvement

`preserved-local-context-v4` takes the maximum of mutually exclusive static instruction branches, retaining condition text and conservative loop/dynamic terms. CHOICE/PRESENCE omit the constraint paragraph bound because deterministic-local-v3/v4 categorization never renders that paragraph. Prompts, decoder masks, legal choices and token limits are unchanged. Certificates intentionally change because the safe sufficient bound is smaller.

The240-case CPU audit over the original60 tasks now admits18/60 on Nemo, versus14/60 previously. Nemo has41 context refusals and1 structural rejection. Qwen8, Qwen14 and Mistral7 still have0 admissions,59 context refusals and1 structural rejection each. This remains a major practical limitation: these refusals do not establish unsatisfiability. Further improvement needs sound bounds for per-hole renderings and tokenizer expansion; never relax a bound merely to admit a benchmark.

## Recorded harness issues

The initial real-tokenizer runner completed Mistral and stopped before Nemo because it reused an immutable vocabulary export path. The remaining three profiles ran in a separate directory after using model-specific paths; no completed Mistral row was replaced. The initial generated runner lacked an explicit EOS id on the reference tokenizer and stopped before generation; its manifest/log remain, with the corrected run separate. Initial source hash and source are preserved. GPU setup issues/results are tracked separately.

## Evidence and next validation

Raw cohort directories are siblings of this report, named `schemamason-termination-stress-20261209`, `schemamason-termination-stress-20261209-remaining`, `schemamason-large-context-stress-20261209`, and `schemamason-generated-stress-v2-20261209`. Coverage: `schemamason-admission-coverage-v4-20261209/coverage.json`. Reproducible drivers: experiments/analysis/schemamason_{termination_stress,large_context_stress,generated_termination_stress}.py. No original GPU scores were changed.

The separate A40 GPU pilot compares the two committed runtime optimizations with their unchanged admission-v3 control, preserving matched prompts and masks. It does not mix this admission-v4 change into the speed comparison. GPU smoke, end-to-end timings, semantic-equivalence verification and stop confirmation remain in progress. Broader project gates are not reassessed by this finite stress evidence.

## Full production hole limits

Four additional actual-Mistral adversarial executions use the original4096-byte hole budget and32768-token context window: unconstrained strings and `^a*b$` strings, each with extension/whitespace preference. All four reach exactly4096 serialized bytes and4097 selected tokens including EOS, terminate schema-valid, and stay below their admitted context bound. The suffix-required strings retain the mandatory `b` before closure. Evidence: `schemamason-full-hole-stress-20261209/`; driver `experiments/analysis/schemamason_full_hole_stress.py`. This directly exercises long repeated patterns/whitespace at production limits.
