# Context delivery audit: source reaches the model interface

2026-11-29. Read-only audit of the original targeted60 study. No implementation or
raw measurement edits. Scope: **all360scheduled ours cells**, three repetitions,
cold and resident artifacts, Qwen3-8B revision
`b968826d9c46dd6066d109eabc6255188de91218`, reasoning off.

## Finding

**No missing source/context or token-prefix reset was found in any completed
record.** The source facts are present in actual recorded model input token
sequences throughout hole filling. The semantic failures therefore cannot be
explained by a blanket claim that the harness forgot to supply the source.
This does not establish that the current interface helps the model use that source.

| Audit | Result |
|---|---:|
| Scheduled evaluation records | 360 |
| Completed records containing calls | 311 |
| Compiler rejection records | 8 |
| Later cells skipped for known rejection | 40 |
| Interrupted cell with no saved calls | 1 |
| Actual recorded model calls audited | 7,198 |
| Between-hole transitions audited | 6,887 |
| Entire frozen source/task in decoded input | 7,198 / 7,198 |
| Input IDs decode exactly to logged input text | 7,198 / 7,198 |
| First call's complete input-token prefix retained | 7,198 / 7,198 |
| Previous accepted token IDs retained, excluding EOS | Every applicable transition |
| Cached-prefix lengths and per-hole prefill counters consistent | Every applicable call |
| Saved input matches frozen task input | Every generated record |
| Reasoning calls | 0 |
| Maximum input length | 18,621 tokens |
| Minimum remaining model context at a hole | 22,339 tokens (40,960 total) |
| Total actual prefill-input counter, all generated records | 1,318,563 tokens |

The sum of full logical input lengths across calls is35,539,710 tokens, but this
is NOT the prefill work: retained prefixes are cached. The counters account for
only new prompt suffixes. Do not misreport the larger number as repeated processing.

The unauditable cell is
`shard-3/rep-0/evaluations/B-kb_95_Normalized__ours__cold.json`: marked interrupted,
no calls, and no automatic retry. It is not evidence of missing source or failed
schema conformance. Rejections do not reach model generation.

## What the checks actually establish

For each saved call, the audit independently decodes `input_ids` using the pinned
local Qwen tokenizer and compares to `input_text`. It verifies the complete original
`prompt_or_description` appears exactly once, and the original first user message
is unchanged. For every subsequent call it checks:

```
next_input_ids[:len(previous_input_ids + previous_answer_without_EOS)]
    == previous_input_ids + previous_answer_without_EOS
```

The expected prefill suffix length agrees with the per-hole counter and the
record's total prefill counter. Every call retains the initial source and all earlier
answers; there is no observed source truncation, reset or duplicated complete source
prompt. This covers successful and semantically failing completed documents alike.

**Limit of evidence:** saved call inputs are recorded immediately before
`Session.prefix`; GPU KV tensors and every GPU forward-input tensor were not dumped.
The raw data therefore proves input-interface content and exact prefix accounting,
not an independent forensic hash of GPU memory. The inspected forward path and CPU
cache-equivalence check below support the intended execution; they cannot prove the
historical8B GPU tensors were bitwise correct. There is no positive evidence of a
cache corruption bug in these records.

## Runtime path and frozen-source check

1. `resident_experiment.evaluate` creates a new Session for each document and calls
   `artifact.generate(session, instruction(task), task_id=...)`.
2. `instruction(task)` returns the original `input.prompt_or_description` unchanged.
   The extraction source is embedded in that task text. The separate `source` argument
   is empty in this study; **that does not mean the extraction context is missing**.
3. `PreparedSchema.generate` rejects a session with prior calls, IDs or KV; it copies
   the immutable prepared case and installs the current task. Saved artifacts clear
   task/source fields, so an artifact reused for another request does not retain a
   previous request's source text.
4. `initial_context` includes the entire task plus the reference schema. Subsequent
   `append_prompt_ids` calls retain sampled IDs verbatim and append only the next
   chat-turn suffix, avoiding chat-template rewriting of earlier answers.
5. `Session.prefix` compares actual retained token IDs, crops only on a mismatch,
   and forwards only the missing suffix with `past_key_values=self.cache`.
   The verified append-only token relations mean no crop/reset is needed between
   these completed holes. The measured counters agree with that path.
6. Generated JSON answers are appended as assistant turns. Option answers are raw
   indices, not a resolved JSON document prefix; this remains a semantic-interface
   concern even though context retention works correctly.

The current versions of the following files are byte-identical to frozen commit
`b335f04f` (retained in local historical Git), preventing a current-code/historical-run
mix-up: `sequential_holes.py`, `sequential_prompt.py`, `prepared_schema.py`,
`resident_experiment.py`, `experiment1_gpu.py`, `unlimited_session.py`, and
`benchmarking/grammar_headroom/structured_generation_session.py`.
The run manifest also records matching hashes for sequential_holes, prepared_schema
and resident_experiment. The backend session hash from that frozen revision is
`369d14b62bf0aac53b6aaedcd231cad85f4b3c91bc6c1436dc54e5a101e60457`.

## CPU check of the actual cache execution path

A tiny randomly initialized two-layer Qwen3 (hidden32, FP32, seed42) exercised the
actual `Session.prefix` and `Session.forward` methods. It prefills5initial tokens,
decodes3tokens individually, then appends3deterministic tokens. The cached next-token
logits match a fresh forward over all11tokens:

- Exactly3new tokens were prefetched at the final handoff.
- Retained IDs equal the entire expected11-token sequence.
- Maximum absolute logit difference: **5.960464477539063e-08**.
- `allclose(atol=1e-6, rtol=1e-5)` passes.

This isolates basic cache semantics without GPU spending. It does not test the
benchmark8B weights, BF16 GPU kernels, source understanding or semantic accuracy.

## Remaining interface problems to test

| Example | What the audit rules out | What remains plausible |
|---|---|---|
| M-eval-052: density320.0 and dissolved ions142.3 omitted | Both facts remain in each actual input token sequence | Generic optional-presence question encourages omission; more model decisions introduce error opportunities |
| M-eval-262: seven actions instead of three | Full source is available at count and item holes | Early count decision confuses seven trails with three actions, then runtime requires fillers |
| M-eval-176: returns field name | Source identifier is present | Whole-document extraction instructions conflict with single-hole framing |
| M-eval-219: wrong selected techniques | Source and earlier index replies are retained | Enum order mismatch and renumbering require the model to reconstruct meaning from unstable indices |

For144generated records, the initial upstream task visibly contains `Schema:` and
the wrapper additionally appends `Reference JSON Schema:`. This is confirmed schema
redundancy for that subset, not repeated source-prefill work. Other tasks may use
different schema wording;144is the count under this explicit marker test, not a
claim that every possible duplication was detected. The complete source task itself
appears once per logical input in all7,198calls.

No initial reasoning is copied into prompts in this run. All calls are final-answer
calls, `reasoning=False`, with the chat template's empty thinking preamble. The
original upstream task can still request a full JSON document while the wrapper
says to answer only a question; that contradictory framing warrants an ablation.

Reference values and semantic rubrics do not feed the model through the inspected
call path: generation receives the input prompt and schema. References are used
for sharding/load estimates, preflight scoring and post-generation scoring. A source
fact also occurring in a reference is not evidence of reference leakage. This is a
code-path audit, not a certification of all upstream dataset provenance.

## Reproduction and next instrumentation

From the repository root:

```bash
.venv-structured-gen/bin/python -m experiments.analysis.audit_context_delivery \
  --tokenizer /Users/tejguntuku/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218 \
  > /tmp/targeted60_context_audit.json
```

The JSON includes each generated record's raw file path, SHA256, input/schema/output
hashes, call count, token lengths, prefill accounting and any failing checks. Raw
study artifacts remain untouched. The tokenizer must be locally cached; the script
does not download models or start GPU work.

For the next pilot, retain this input trace and add explicit source-span IDs,
cache-prefix length before/after handoff and crop/reset events. Compare controlled
source-aware prompts and continuous-prefix generation while holding source/model/
sampling fixed. Preserve exact sampled string escapes at the runtime seam. Do not
respond to these findings by repeatedly copying the source into every new prompt:
source retention is already working, and that would add context cost without
addressing the observed presence/count/index decisions.
