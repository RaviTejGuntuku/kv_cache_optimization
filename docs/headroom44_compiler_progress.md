# Original headroom44: compiler progress, 2026-11-26

**Latest checkpoint:** [29/44 compiler acceptance, completed changes and remaining blockers](implementation_progress_20261126_compatibility.md). Counts below preserve the earlier planning snapshot.

This checkpoint uses all 44 original schemas, verified against their recorded byte hashes. It does not rewrite schemas or inject missing dependencies.

## Current result

- Our compiler: **22/44 accepted** (6/24 stress, 16/20 controls), up from 21/44. The identifier patch alone did not change the total; the closed-key disjointness proof added one complete schema.
- Among 29 schemas with historical XGrammar or llguidance generation failures, **9 compile**. This is not evidence that our generator completes them.
- The separate 30-task GPU study is a different corpus; its 25/25 generation result must not be substituted for this result.

## Implemented change

Draft-04 absolute HTTP(S) root `id` is accepted with local-pointer references. Nested, relative, and fragment identifiers remain rejected; they require scoped reference handling. Valid and invalid instances were checked against the original Draft-04 validator.

The first blocker changed for four schemas, but none yet compiles end to end:

| Schema | Next blocker |
|---|---|
| benchmark-stress-10: JSON schema for Azure IoT Edge Deployment version 2.0 | Draft-04 integer lexical semantics in finite or composed domains pending |
| benchmark-stress-30: JSON schema for CacheManager configuration files | Draft-04 integer lexical semantics in finite or composed domains pending |
| benchmark-stress-36: Root Object | oneOf branches lack a proved disjoint type or required-tag partition |
| benchmark-control-10: vsix-publish | Canonical record must be closed |

## Closed-key exclusivity

The original `benchmark-stress-29` (F5/iApp) now compiles unchanged. Its address and port records require `kind`; its value record is closed and does not declare `kind`. Required-key versus forbidden-key disjointness is a sufficient AOT proof. It introduces no runtime SAT search and does not relax the same-instance composition boundary. The rule does not infer exclusion from optional fields, open objects, or pattern-covered keys.

This case did not belong to the 29 historical constrained-failure schemas. Consequently the accepted count in that subset remains 9; this is a coverage improvement, not a demonstrated baseline failure advantage.

Validation: 427 Python tests and OCaml tests passed after the identifier patch; 16 focused alternative/reference tests passed after the closed-key proof. The full44 audit was rerun after both changes.

## Next implementation priorities

1. Open pattern-key dictionaries: four unchanged stress schemas stop at this constructor. Preserve key constraints and semantic alternatives; do not silently close the object.
2. Exclusive object alternatives: several schemas have ordinary `oneOf` branches that overlap. A branch choice alone does not prove exactly-one validity. Add explicit, verified exclusions where supported.
3. Legacy-dialect adapters and nested-array uniqueness: keep each change separately tested against the original dialect and frozen schema.

These are first blockers, not projected whole-schema coverage gains. Further blockers can appear after each fix.

## Continuous comparison contract

For each coherent change: run focused oracle-based tests, rerun the unchanged44 compiler audit, and compare the same source schemas with the installed baselines. Keep three measurements distinct:

1. Schema translation and tokenizer-specific grammar/matcher construction.
2. Enforcement on independently validated valid and invalid instances.
3. Model generation: validity, completion, budget exhaustion, and runtime.

Unconstrained decoding has no schema compiler; its compilation column is N/A. It participates in model-generation comparisons. CPU construction uses the recorded local Qwen3-4B tokenizer; it is not a new Qwen3-8B GPU comparison. Baseline construction timing includes Python imports and cannot be used as isolated compiler latency.

The comparison uses XGrammar 0.2.8 (`strict_mode=False`, both property-order modes) and llguidance 1.9.1 (`lenient=False`, `coerce_one_of=False`). These match the schema options in the latest GPU harness. A per-backend 60-second diagnostic timeout is reported as timeout, not unsupported.

## Reproduction

```sh
.venv-structured-gen/bin/python -m implementation.audit_headroom_compilation --output <fresh-directory>
.venv-structured-gen/bin/python -m implementation.audit_headroom_baselines --compiler-audit <fresh-directory> --output <fresh-baseline-directory> --tokenizer implementation/build/tokenizers/qwen3-4b
```

## Baseline checkpoint

CPU construction completed on all44: XGrammar fixed43/44, XGrammar any-order43/44, strict llguidance24/44; our latest compiler22/44. These counts measure construction, not enforcement or generation. See the [per-schema comparison](../experiments/results/pilot_20261126_headroom44_baseline_construction/README.md).

On the unchanged PII schema, our generator preserves the two exclusive alternatives; both XGrammar mask modes admit the independently invalid “both” and “neither” instances, and strict llguidance rejects the schema. See [exact instances and replay results](../experiments/results/pilot_20261126_headroom35_exclusivity/README.md). This is a CPU enforcement diagnostic, not model-output frequency. Unconstrained generation still needs a fresh model run on these probes.
