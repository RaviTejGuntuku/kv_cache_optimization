# Prepared vocabulary runtime optimization — December 9, 2026

Prepared handles now convert and serialize the local-frontier vocabulary during preparation or disk load. Each document still starts a fresh native runtime and sends the identical registration payload. Native validation, byte coverage, EOS behavior, masks, prompt rendering and decoding are unchanged. No model inference or KV state is reused.

The cached vocabulary is immutable. An EOS designation that blanks an additional ordinary token uses the original conversion/serialization behavior without mutating the cache. Direct generation without a prepared handle retains its existing path. Preparation reports `local_vocabulary_prepare_seconds` and includes it in total preparation/load time.

## CPU measurements

Actual pinned Nemo vocabulary from the verified GPU pilot: 131,072 tokens. Five alternating baseline/prepared measurements after an unmeasured equality comparison.

| Python vocabulary conversion/serialization | Before | Prepared |
|---|---:|---:|
| Mean | 1,056.08 ms | 1.20 ms |
| Median | 1,059.89 ms | 1.10 ms |

One-time preparation: 1.087 seconds. Retained serialized prefix: 3,624,823 bytes, plus the tuple of vocabulary references. Native pipe transfer and registration still occur and are excluded from these measurements. This is a Mac CPU component result, not a GPU end-to-end speedup. Raw observations, model pin, source-vocabulary SHA256 and payload SHA256 are in `measurements.json`; reproducible driver: `experiments/analysis/schemamason_vocabulary_reuse_benchmark.py`.

## Correctness evidence and limitations

- All measured protocol payloads match byte-for-byte, including the complete token vocabulary and EOS list.
- 25 targeted tests pass across prepared vocabulary, context admission, prepared schema, semantic codecs and semantic generation.
- Tests compare original and prepared paths on resident/disk-loaded handles, repeated fresh documents, Unicode output, prompt IDs, output IDs and mask diagnostics. Additional checks cover special-token blanking, ordinary-token EOS overrides, cache isolation and exact newline transport.
- 18 additional runtime/local-answer/output-contract/context-diagnostic tests pass.
- The broader map suite ran 15 tests and reported 10 failure records (including subtests), expecting `MAP_VALUE` where the current native runtime emits other hole kinds. All 10 reproduce with the previous committed runtime adapter. These tests bypass the new prepared-vocabulary path; the existing map behavior remains unresolved and was not changed to improve this benchmark.

No new GPU resources provisioned. Prior pilot pod remains last-confirmed stopped; original results and semantic scores are untouched. Overall correctness gates remain 3/7; this optimization does not establish a universal termination proof or improve conservative admission coverage. Next performance check: matched GPU end-to-end measurement including compilation and with a precompiled schema.
