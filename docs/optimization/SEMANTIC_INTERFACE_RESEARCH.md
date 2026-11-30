# Semantic interface research: what to test before blaming model capability

Research date: 2026-11-29. Read-only literature review; no production changes or GPU runs. Local evidence refers to `20261129_original60_semantic_questions`, before the scalar-map cohort finishes. Historical baseline successes are useful controls, not matched causal experiments.

**Conclusion:** schema correctness and semantic extraction are separate contracts. Our wrong answers establish a weakness of the tested system, not an intrinsic inability of the model. A different interface already lets the same model answer some of these tasks. We should investigate representations, decomposition, and evaluation quality while preserving the schema and one-shot generation contract.

## What primary research actually establishes

| Primary source | Finding relevant to us | Limit on the inference |
|---|---|---|
| [Park et al., Grammar-Aligned Decoding, NeurIPS 2024](https://arxiv.org/html/2405.21047v2) | Ordinary next-token grammar masking need not sample from the original model distribution conditioned on the entire grammar. ASAp uses information from repeated samples to improve its approximation; exact alignment is generally intractable. | It does not prove our semantic errors are caused by masking, that lower removed mass means greater truth, or that local holes outperform full documents. ASAp is not a free one-shot correction; adopting repeated sampling would change our experiment. |
| [Geng et al., Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.674/) | Input-dependent grammars improve results in studied information extraction, entity disambiguation, and constituency-parsing settings. Constraints can help task accuracy, not merely formatting. | Neither a universal endorsement nor rejection of masks follows. Their task-specific output representations are not our arbitrary JSON Schema compiler; evaluate our representation rather than declaring constrained decoding inherently harmful. |
| [Khot et al., Decomposed Prompting, ICLR 2023](https://arxiv.org/abs/2210.02406) | Modular subtask prompts and symbolic handlers improve studied symbolic and multi-hop reasoning tasks; the modules can be varied independently. | This supports studying the compiler's question interface. It does **not** show that every JSON property should be a separate question, or that a learned decomposition and our deterministic schema decomposition are equivalent. |
| [Sclar et al., prompt-format sensitivity, ICLR 2024](https://arxiv.org/abs/2310.11324) | Meaning-preserving prompt formatting can substantially change model performance; the paper proposes measuring performance across plausible formats. | A single failed template cannot establish model incapacity. Conversely, selecting the best template on the reported test set overstates generalization. Freeze templates before a held-out evaluation. |
| [Ferguson et al., ExtractBench, 2026](https://arxiv.org/html/2602.12247v2) | The benchmark evaluates nested extraction using field-specific metrics, numeric tolerances, semantic equivalence, array alignment, and omission versus hallucination. Its structured-output experiment reports worse aggregate results, including outright schema rejection. | Aggregate failure mixes acceptance, completion, and content accuracy. Its proposed explanation that grammar overhead competes with content attention is a hypothesis, not demonstrated model causality. Borrow scoring distinctions, not that causal explanation. |

ExtractBench identity matters: the cited paper is **“A Benchmark and Evaluation Methodology for Complex Structured Extraction” (2602.12247)**. A separate [enterprise extraction paper](https://arxiv.org/abs/2607.29677) uses the same short name. Do not merge their task counts or conclusions. Our older development-suite documentation explicitly says its research-schema witness is **not** a verified original ExtractBench semantic task (`docs/development_suite/README.md`).

## Four falsifiable interface hypotheses

All variants retain original source facts, schema, masks, limits, no retries, and the same model/sampling configuration. Templates depend on schema metadata and hole type, never expected answers or task IDs. These are proposed experiments, not established fixes.

| Hypothesis | Concrete motivating observation | Small controlled comparison / falsifier |
|---|---|---|
| **Describe semantic alternatives, not serialized predicates.** | M253 chooses the branch excluding `precision` despite that source request. Its initial choice is unblocked; only the later value conflicts with the chosen branch. | Render compiler-known branch predicates and consequences in plain language versus current `schema_json` options. Preserve both languages. If branch selection does not improve across analogous cases, reject this explanation rather than weakening masks. |
| **Stable answer identities reduce avoidable translation.** | M286 source enum assigns herbal index 3; inserting missing first makes answer 3 mean oolong. This is suggestive, not causal proof. | Keep original enum indices, append missing, and compare with the shifted menu. Include M276 as a negative control: it is wrong despite aligned indices. Report changed choices, not just aggregate validity. |
| **Extract coherent semantic units with their metadata.** | Scalar-map tasks ask include-map and add-key decisions separately, often producing empty maps. B831 loses resolved Quantity/parent descriptions; it invents an unnecessary `75%` value. | Finish the independently frozen atomic scalar-map comparison first. Separately test preservation of existing resolved descriptions. Do not combine these interventions or extend to arbitrary full-document masks. Improvements should appear as fewer omissions/extras in the relevant fields without new schema failures. |
| **Make answer framing concrete and source extraction explicit.** | M176 outputs its field name; M219 copies response instructions into a string. The short identifier C12 alone fails minLength10, whereas a complete source-supported phrase is available. | Compare a deterministic field/type extraction stem plus one unrelated formatting example with the existing generic stem. Preserve full source and restrictions. Check instruction text copied into values, field-name echoes, omissions, and accuracy. A generic example must not contain case-specific facts. |

Decomposition may also lose joint reasoning across related fields. That is a separate hypothesis requiring paired examples, not a license to group arbitrary objects. For now, do not conflate T03's complex-record count error with the independently constructible scalar-map experiment.

## Task and evaluator quality are experimental variables too

Before calling a wrong answer a model failure, review the **source–schema–rubric triple**, blind to system identity where practical:

1. Is the requested fact supplied, inferable under the task, or genuinely absent? A required but unsupported fact is a task/contract conflict, not ordinary extraction failure.
2. Can a source-faithful answer satisfy the schema? Test the reference with the independent validator. Distinguish an invalid reference from an ambiguous natural-language answer. M219 illustrates a valid longer phrase versus an invalid short identifier.
3. Does scoring admit legitimate equivalents? Specify numeric tolerance, identifier exactness, units, array alignment, and optional omissions *before* scoring. Do not tune tolerances to forgive one system.
4. Report separate schema conformance and semantic facts: correct, wrong, omitted, unsupported extra, and unresolved review. Provide both document-level and field-level rates; a single omission should not hide all correct fields.

These checks may expose benchmark defects, but baseline success is evidence against casually dismissing a task. Keep the task visible and report adjudication; do not replace failures to manufacture a win.

## Measurement and a bounded model comparison

At each decision retain the rendered question, answer, candidate mapping, removed mass, whether the pre-mask argmax was blocked, and the first irreversible semantic divergence. Verify a correct answer's reachability separately on CPU; a valid reference replay is not model accuracy.

Removed mass is a **local conflict diagnostic**. Summing it is neither a probability that the document is wrong nor an estimate of the full conditional distribution. Different interfaces condition on different prefixes and predict different units, so their aggregate mass totals are not automatically comparable.

After a fixed prompt variant is selected on development cases, run one second model on the same frozen case set with its documented chat template, same reasoning setting, and the same schema constraints. Compare paired per-field errors. Improvement would show model–interface interaction, not prove the first model fundamentally incapable; no improvement would still not establish irreducibility. Keep all model results, without choosing a model separately for each test answer.

Start with the existing 13 current-failure/baseline-success diagnostic cases plus unchanged success controls. This is **development evidence** because we inspected these failures. Reserve separate benchmark examples for final claims. One controlled cohort per hypothesis gives an initial decision; repetitions quantify variability, while a fresh held-out cohort tests generalization. Neither retries nor schema relaxation is needed for this research plan.
