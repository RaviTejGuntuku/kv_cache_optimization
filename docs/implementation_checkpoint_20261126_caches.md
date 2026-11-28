# Compiler/runtime checkpoint: caching and measured GPU comparison

The end-to-end engine works on the 15-task development comparison. The full supported compiler profile and production serving integration are **not finished**. This checkpoint does not replace the corpus acceptance audit or certify soundness for every accepted schema.

## Completed implementation

- Successful compiled schemas have a bounded process-local cache, keyed by exact source, compiler identity, and generation/profile limits; callers receive isolated artifacts.
- Immutable native mask domains are reused with bounded retention; mutable request state stays separate. XGrammar and llguidance receive reset, exclusively leased cached matchers in the warm comparison too.
- OCaml compilation reuses numeric/string domains. Repeated emitted DFA leaves can share existing procedures without consuming recursion allowance or changing model handoffs. A 64-field fixture shrank from 1,683,426 to 114,149 bytes; this is a fixture measurement, not a whole-corpus result.
- Optional local prompts remove only provably duplicated committed values. A reproduced prompt shrank from 69,303 to 10,810 tokens without truncating values or capping array length. Prompt variants remain experimental because model choices change. The corrected local variant also passed all 15 GPU tasks; the original local variant passed 14/15, with its failure retained in the report.

Validation: the post-artifact-sharing regression passed **565 tests**; the later prompt change passed its **16 focused tests**. Native compiler tests and related procedure/budget regressions passed. See [test logs](../experiments/results/20261126_warm_preparation/).

## GPU evidence

Same RTX 4090, Qwen3-4B, greedy decoding, 8192 generated tokens per document. Fifteen unchanged development tasks; three latency repetitions each. Independent schema validation:

| Method | Valid tasks |
|---|---:|
| Our full-prompt system |15/15|
| XGrammar fixed order |15/15|
| XGrammar arbitrary order |15/15|
| Plain decoding |13/15|
| Strict llguidance |8/15|
| JSONformer |6/15|

Every task/method produced identical results across the three repetitions. The table therefore reports unique tasks, not 45 independent successes. Our warm time was below fixed-order XGrammar on six tasks and above it on nine. This configuration does **not** demonstrate a validity or overall performance win over XGrammar. Strict llguidance rejects six schemas and exhausts its token allowance on D13. JSONformer errors on nine tasks. Baseline prompts, versions, limits, and native JSONformer retry/field-limit differences are recorded in the report.

[Complete measurements and caveats](../experiments/results/20261126_warm_gpu/README.md) · [Per-task times](../experiments/results/20261126_warm_gpu/full-summary.md) · [Prompt ablations](../experiments/results/20261126_warm_gpu/prompt-ablation.md).

## Remaining work, in priority order

1. **Compiler coverage:** resolve the remaining in-scope constructors/normalization cases in the tracked audit, including matching over optional record fields. Recheck complete schemas after each change; removing a first blocker is not acceptance.
2. **Large artifacts:** CloudFormation remains unresolved after sharing. Final JSON serialization still creates excessive memory pressure. No emitted artifact means no acceptance or native-execution claim. Address serialization separately; do not silently impose a compilation timeout.
3. **Prompt/model cost:** retain the full prompt as the default until a better interface is evaluated across both conformance and semantic tasks. Local context can reduce cost or change choices adversely. Prompt length alone is not latency.
4. **Serving:** integrate and validate one production backend, including request isolation, cancellation, and measured throughput. Current GPU measurements use a serial Transformers harness; no production serving speedup is established.
5. **Evaluation:** freeze the supported profile, finish corpus accounting, and run held-out benchmark sweeps. The repeatedly optimized 15-task development set is not held-out evidence.

GPU binaries are frozen and identified by hashes in each result. The later local compiler sharing change was tested on CPU and was not substituted mid-experiment.
