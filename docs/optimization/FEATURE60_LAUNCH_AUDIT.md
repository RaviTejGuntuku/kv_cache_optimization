# Feature60 launch audit

2026-11-30. CPU/read-only audit of launch behavior, followed by parent-authorized baseline diagnostic instrumentation in `bb12b11fe`. No GPU work or scoring changes. Latest instruction prioritizes **ours versus XGrammar**, one repetition: 60 tasks × 4 models × 2 systems × 2 cache conditions = **960 cells**. The proposal document's older four-system/three-repetition totals must not be used as the new launch authorization.

## Verdict

No demonstrated schema-invalid **successful** result bug in the audited paths. CPU execution supports proceeding to the real integration pilot, not directly declaring all four models/GPU measurements ready. The remaining concrete gates are runner cache isolation, complete diagnostics, the GPU forced-span/precision smoke test, and measurement labels below.

## CPU evidence

- 41 tests passed: `test_forced_baseline_generation`, `test_feature_coverage60_scoring`, `test_resident_experiment`.
- 12 tests passed: `test_forced_tokens`, `test_prompt_model_catalog`.
- After baseline trace instrumentation, 26 tests passed: `test_measured_mask_trace`, `test_forced_baseline_generation`, `test_resident_experiment`.
- Actual locally cached pinned tokenizers/configurations for Qwen3-8B, Qwen3-14B, Mistral-7B-Instruct-v0.3 and Mistral-Nemo-Instruct-2407 instantiated both baseline tokenizer adapters and prepared `{ "const": {"id":3} }`. No weights downloaded or GPU used.

| Model | Generation EOS IDs | XGrammar initial forced proposal |
|---|---|---|
| Qwen3-8B |151643,151645|`{"id":3}`, five tokens|
| Qwen3-14B |151643,151645|`{"id":3}`, five tokens|
| Mistral7B |2|Empty; safe ordinary decoding fallback|
| Nemo12B |2|`{"id":3}`, five tokens|

An empty proposal is not rejection: XGrammar's text-tokenization seam must reproduce exact bytes and pass forked matcher acceptance. Mistral's SentencePiece behavior can prevent this optimization at a particular boundary. Do not advertise equal jump-forward effectiveness across tokenizers. llguidance's initial proposals were empty in this smoke test; its actual native forced execution is separately covered by CPU matcher tests, but it is no longer first-pass scope.

## Forced spans, EOS and conformance

`forced_baseline_generation.generate_forced_baseline` uses actual XGrammar `find_jump_forward_string`, byte verification and forked acceptance; commits tokens to the live matcher; then sends the entire span through `session.forward(...,kind='prefill')` on the same KV. It does not splice unprocessed output or pretend skipped logits were evaluated. Stops are never forced. Whole-span context capacity is checked before mutation, and output tokens include forced tokens for any supplied token budget.

Session EOS comes from the pinned model generation configuration. XGrammar preprocessing gets that EOS set; llguidance maps alternate model EOS to its primary stop ID. Native semantic questions handle EOS separately from content bytes. Mistral's anchored initial system message has explicit CPU coverage, avoiding relocation of protocol text on each new user turn. Real model-load/NF4 behavior on Vista ARM/GH remains a GPU gate; local tokenizer checks cannot prove bitsandbytes kernel availability or full-context memory fit.

Strict parsing rejects duplicate keys and non-JSON numbers and preserves decimal numbers. Baselines validate only after EOS; incomplete output is not counted as successful. Ours independently validates native success and raises `SCHEMA_VIOLATING_SEMANTIC_SUCCESS` on disagreement. `evaluate` catches that as runtime failure, not valid completion. The runner should preserve this assertion text as an invariant-failure diagnostic rather than merge it into ordinary model failures.

The validator dispatches declared dialects, defaulting to Draft2020-12. This frozen60 has only one explicit `$schema`, itself Draft2020-12; therefore no dialect mismatch was found in this suite. Exact `multipleOf` checking and format-annotation semantics match the specification.

## Diagnostics: fixed and remaining

`bb12b11fe` adds baseline argmax token ID, selected token ID, exact bit-packed masks compressed with zlib/base64, vocabulary width, bit order and packed-byte SHA256. Roundtrip tests verify identical masks/logits. Forced accepts bypass this wrapper, so forced positions cannot overwrite the previous sampled decision. Their mass remains N/A. Compression/synchronization overhead is inside measured instrumented generation, not subtracted afterward.

The semantic local mask already records selected/argmax IDs, removed mass, allowed count and a mask hash. At audit time it does **not** record `eos_allowed` or compressed bits. Parent owns that follow-up. A hash alone cannot reconstruct a mask: if choosing replay instead of bitsets, preserve the exact artifact/vocabulary/configuration and all accepted per-hole tokens, and label replay as replay. Native and prepared scalar paths both need coverage, not only local constructors.

## Cache, timing and memory gates

- `BaselineArtifacts` deliberately uses caching XGrammar compilers. Calling `prepare` repeatedly on one compiler is **not cold compilation**. The new runner must clear that compiler's cache or create an isolated compiler for every cold cell, retaining only shared tokenizer preprocessing. Resident cells use fresh matchers from the retained compiled artifact. Existing helper code does not by itself enforce the matrix's cold semantics.
- Normal request/generation timers exclude independent validation. CUDA work is synchronized at request boundaries. Forced proposal and forced prefill are nested components, not additive to generation time.
- Ours constructs initial context before native `generator_ready`; baselines construct/tokenize their prompt after `generator_ready`. Total request charges both, but the generation subcomponent/deadline boundary differs by that preparation work. Align those boundaries or state the difference explicitly; do not claim identical component boundaries as currently implemented.
- `MemoryProbe` finishes after validation. Its peak currently measures **validated-request process-tree memory**, including the validator/Node child, not isolated generator memory. Split sampling at validation start if the headline requires generator-only peaks; otherwise label this measure accurately and add separate preparation/artifact measurements in the runner.
- Retained RSS delta is not exact artifact ownership. Shared tokenizer/model/process baselines, native children, allocator retention and sampled short peaks require the caveats already in the spec. A four-model context/VRAM pilot remains necessary; native model context length does not guarantee that length fits allocated GPU memory.

## Semantic scoring and runner obligations

`feature_coverage60_scoring.score` verifies task identity against the frozen manifest, then uses trusted rubric metadata; caller-supplied rubric edits do not replace it. Schema validity is not a scoring prerequisite. Reviewed historical aliases intentionally reuse their source rubrics. Paraphrases/additional facts needing review are not automatic passes. Set-valued semantics may ignore repetition while schema uniqueness fails: this separation is intentional, not a conformance bug.

`resident_experiment.evaluate` still appends its generic legacy `semantic_score`; the new runner must invoke and prominently store the feature60 scorer separately. It must also implement the approved logged single-fence semantic extraction rule while retaining strict whole-response schema/framing outcomes. Neither requirement is automatically satisfied by the resident helper alone.

Before freezing the main run: record manifest/rubric/source/package/model/tokenizer/artifact hashes; prove cold and resident reset behavior; verify real forced spans and all required diagnostics in the five-task pilot; retain pilot versions separately if fixes follow. One repetition supplies single-run latency, not confidence intervals or best-of outcomes.
