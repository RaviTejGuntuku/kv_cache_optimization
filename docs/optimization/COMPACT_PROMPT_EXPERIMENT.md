# Compact question experiment (CPU implementation, not GPU evidence)

Frozen template version: `compact-questions-v1` in `implementation/compact_question_prompt.py`. No generation/scorer integration or GPU execution is part of this change.

The renderer consumes the existing typed Question: field path/description/restrictions, stable options, encoding and ordered group fields. It returns one user message. `render_ack` uses existing option validation and identity resolution. It never sorts or renumbers options, invents task facts, or changes schema/mask enforcement.

`build_messages(initial_messages, question, mode=...)` provides two explicit context policies:

- `sequential`: retain supplied history after the initial context, then append the current compact question.
- `independent`: initial context plus current question only. Nonempty history is rejected. Caller may supply ordered `(path,value)` accepted dependencies; no unrestricted committed-history discovery occurs here.

Dependency sufficiency is a caller obligation. Independent questions are not safe merely because their prompts fit: the compiler/runtime must identify the accepted state actually needed by that decision. Initial context remains intact. Neither policy truncates sources, paths, option lists, descriptions or accepted values.

Questions shorten generic stems/answer instructions and deduplicate identical restriction lines and unavailable-value entries. Unavailable names appear only if supplied in the Question AST, once rather than as both blocked names and canonical excluded wires. Domain instructions remain supplied text; exact duplicates of descriptions are removed. Distinct constraints/options remain visible. Optional values retain the missing sentinel and distinction from null/false/zero/empty; maps keep "missing" as data. Whole-list answers still prohibit filler and preserve requested/source order.

## CPU token measurements

A deterministic six-kind fixture covers category, value, optional value, simple list, scalar map and group. Field path `/record/value`, string restriction; category options finish/add; group has two fields. Measurements tokenize question bodies only, without chat wrappers or initial context, using cached `tokenizer.json` files. No model inference or semantic score is implied.

| Cached tokenizer | Existing body total | Compact body total | Reduction |
|---|---:|---:|---:|
| Qwen3-8B (`b968826d...`) | 491 | 276 | 43.8% |
| Qwen3-14B (`40c06982...`) | 491 | 276 | 43.8% |
| Mistral-7B-v0.3 (`c170c708...`) | 538 | 302 | 43.9% |
| Mistral-Nemo (`04d8a905...`) | 500 | 283 | 43.4% |

These are fixture measurements, not an original60 replay or evidence of semantic improvement. Five CPU tests cover all kinds, stable/noncontiguous indices, literal answers, deduplication, context-policy isolation, dependency values, determinism and absence of truncation.

## Context certification boundary

`rendered_content_bytes(messages)` gives exact UTF8 content bytes, including dynamic supplied paths/options/values. It is **not** a tokenizer bound, chat-wrapper bound or future-state bound. Root integration must measure the rendered chat and certify any future-state envelope separately. No heuristic maximum-string experiment is a proof.

Cached backend audit:

- Qwen8/14: NFC normalization; isolated regex splitting then ByteLevel with no prefix insertion. NFC can expand bytes, so raw-input byte count alone is not certified. A normalization-table/version-supported bound or refusal to certify an unknown profile is necessary.
- Mistral7: no normalizer; Metaspace replaces spaces with `▁` and may prepend it once. A conservative transformed-byte bound is `3 * input_UTF8_bytes + 3`, before validating BPE fallback and accounting for actual chat-template/BOS processing.
- Nemo: no normalizer; isolated regex splitting then ByteLevel without prefix insertion. Validate byte alphabet coverage, added-token behavior and actual wrapper processing before using a byte-based bound.

Both Mistral tokenizers have a TemplateProcessing BOS insertion when special-token processing is enabled; chat rendering must avoid missing or double-counting this. Unknown tokenizer profiles must not inherit a certificate from these observations.

## Future evaluation

Freeze templates before GPU testing. Compare existing sequential, compact sequential and compact independent on the same task/model/decoding/mask settings. Record conformance, source fidelity, context failures, actual prompt/answer tokens, removed mass and latency. Independent mode may reduce accumulated context but cannot by itself prevent unsupported additional-field choices. No retries or mask weakening are introduced. Per-model prompt auto-optimization is a future direction, with held-out validation and frozen exports rather than task-specific answers.
