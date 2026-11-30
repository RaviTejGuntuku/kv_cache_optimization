# Special control tokens in value masks

Read-only audit, 2026-11-30. No masks, prompts, raw results, or running cohorts changed.

## Finding

The M-eval-219 failure is **not a JSON Schema mask soundness bug**. The mask correctly rejects a too-short string. Qwen's tokenizer declares the thinking delimiters ordinary added tokens (`special: false`), so our metadata-based special-token exclusion leaves their literal bytes available inside JSON strings. This exposes an unresolved model-control-token policy, rather than evidence that `minLength` should be weakened.

The current implementation deliberately disables declared special/stop IDs. There is no explicit rule that all model control delimiters must be disabled regardless of tokenizer metadata. Consequently, the implementation follows its present byte-language policy, but that policy does not establish a semantic firewall between model control text and data.

## Exact observed case

Local artifact: `experiments/results/20261130_prompt_gepa/search-traces-omit-qwen8/documents/00002/result.json`.
SHA-256: `0735f713a8cb01c598ab2054f38406d713f1c485199839277d8a276c5e29ac33`.
Model: Qwen/Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`; greedy, reasoning off, schema context omitted, mask mode 2, no retries.

Source says **“Field notes reference C12.”** Schema declares optional `notes_ref: {"type":"string","minLength":10}`. Exact identifier `C12` has three characters, so copying it into this field cannot satisfy the schema. Omitting this optional field is schema-valid; the present missing-value instruction does not explicitly explain source/schema conflicts. There is no uniquely justified longer identifier in the source.

Call 29, `/notes_ref`, records this sequence (steps zero-based):

| Step | Raw argmax | Selected token | Interpretation |
|---|---|---|---|
| 0–2 | Accepted | IDs 46316,16,17 | Prefix `"C12` |
| 3 | ID 1, ASCII closing quote; blocked | ID 854, curly closing quote | Adds a literal Unicode character inside the still-open string |
| 4 | ID 151645, EOS; blocked | ID 151668, `</think>` | Literal eight-byte string content |
| 5 onward | Often ID 271, newline sequence; blocked | Repeated ID 151668 | Unescaped newlines are invalid inside a JSON string |
| Penultimate | EOS; blocked | ID 1, ASCII closing quote | At prefix length 4095, only closing quote is allowed |
| Final | EOS; accepted | ID 151645 | Commits the completed value |

There are **511** occurrences of ID 151668, **517** tokens in this call, and a **4096-byte** serialized local answer. The whole document completes and passes schema validation. This is a bounded repetition consuming nearly the entire local byte allowance, not an infinite loop. After the first `</think>`, minimum length is already satisfied: continued repetition is not required by `minLength`; the model prefers other blocked continuations and the surviving token remains attractive.

Whole-document generation: 110.95 seconds; mask host work: 90.35 seconds; 654 sampled tokens. These are observations from this traced run, not a general latency estimate. Call 29's removed-mass mean is approximately 0.98965, with 513 argmax-blocked steps. Tiny numerical values above 1 in stored mass sums are floating-point rounding, not probabilities greater than one.

## Why the token survives

- Pinned `tokenizer_config.json` marks IDs 151667 `<think>` and 151668 `</think>` as **special=false**. IDs 151643 `<|endoftext|>` and 151645 `<|im_end|>` are special=true.
- `implementation/headroom_replay.py:352` exports XGrammar decoded raw bytes, clearing `special_token_ids`, `stop_token_ids`, and EOS. The saved run's vocabulary retains ID 151668 as `[60,47,116,104,105,110,107,62]`.
- `implementation/tokenizer_bytes.py:23` independently follows the same metadata principle for added tokens.
- `implementation/semantic_question_generation.py:109` additionally clears `tokenizer.all_special_ids` and EOS before local vocabulary registration. This does not catch an added token explicitly marked non-special.
- `LocalAnswerEngine.mask` enables EOS only when the native frontier can finish; other tokens are accepted through their bytes. `stream_frontier.hpp:735` rejects empty token byte strings. The literal bytes of `</think>` are legal JSON string content.
- `implementation/sequential_holes.py:18` sets `enable_thinking=False` in the chat template. This is a prompting/template setting, not a hard ban on thinking-delimiter token IDs. Output decoding deliberately uses `skip_special_tokens=False`; silently stripping output would corrupt the correspondence between accepted bytes and returned JSON.

## Could we exclude control IDs while preserving JSON support?

**Unbounded byte language: yes for this verified vocabulary.** Its exported table contains all 256 single-byte values. Removing only IDs 151667/151668 leaves those byte tokens intact. Literal text `</think>` can still be emitted as ordinary byte tokens, including when a schema requires that exact string. Thus disabling the privileged token spelling need not ban the corresponding JSON value.

**Bounded token language: not automatically.** One eight-byte token can be replaced by eight byte tokens. A value reachable within a tight token allowance may become unreachable under the same allowance. Existing token-distance tables, completion certificates, linked artifacts, tokenizer hashes and cache keys must therefore reflect the policy. Do not apply an after-the-fact mask subtraction to a sealed artifact and assume its termination proof survives.

The local constructor path uses `max_value_bytes + 1` as its allowance and checks full byte-token coverage. That gives a natural bytewise completion route, provided those retained tokens still obey the exact native frontier. Other prepared token-budget domains require explicit relinking/revalidation. Context capacity remains a separate limitation.

## Recommendations and limits

1. If adopted, define a **general, versioned tokenizer control policy**, based on documented model protocols and tested token metadata; do not introduce an M219-specific blacklist. Apply it consistently before linking and local vocabulary registration, preserving EOS commit behavior.
2. Test exact constrained literals containing delimiter text, all retained single-byte coverage, minimum-completion bounds, cached-artifact compatibility, and ordinary strings. Report this as a new implementation/configuration, preserving existing cohorts.
3. Keep raw token IDs, selected/argmax tokens, masks, byte progress and termination reason in diagnostics. A control-token policy changes the allowed token distribution; its removed mass should remain visible.
4. Address source/schema conflicts independently: this optional three-character identifier cannot be copied exactly under `minLength:10`. A deterministic prompt contract should explain whether to omit incompatible optional information or report a source/constraint conflict. Do not fabricate padding, weaken the schema, or relabel padding as factual extraction.

Disabling these IDs is **not a guarantee of semantic correctness or fast completion**. The model can repeat ordinary text, spell delimiter text through ordinary tokens, or choose another bad continuation. This audit supplies no evidence that a control-token exclusion repairs M219 or improves aggregate quality; no such rerun was performed.
