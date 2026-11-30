# Static context admission and short questions

Branch: `codex/static-context-short-prompts`. Experimental; do not merge based on
CPU prompt-size measurements alone. Historical GPU results remain unchanged.

## Contract

Before the first model call, certify that **every execution allowed by the
prepared plan and completion limits fits the selected model's context window**.
Reject when the conservative requirement is **greater than or equal to** the
window. This is execution-configuration admission, not schema satisfiability.
A rejection does not prove that no shorter answer could fit.

Inputs: completion-certified/tokenizer-linked plan, actual task and source,
tokenizer/chat template, prompt backend, history mode, and context window.
Output: a request-owned certificate with its identity, initial-context cost,
per-hole prompt/answer/framing bounds, maximum path cost and admission outcome.
The disk schema artifact remains reusable across different tasks and windows.

The existing compiler/linker still checks schema feasibility and local tokenizer
completion. Context admission neither drops alternatives nor reduces answer
allowances, edits sources, retries answers, or weakens masks.

## User-facing acceptance boundary

Successful schema compilation is only the reusable preparation stage. A request is
accepted for generation only after schema feasibility, tokenizer-level bounded
completion, and request-specific context admission all succeed. Before this point,
report "cannot guarantee completion with this configuration" when admission fails.
After this point, the required result is a complete schema-valid document; context
exhaustion or a dead end is an implementation/contract failure, not an allowed
fallback. The guarantee assumes the backend continues executing decode steps;
it is not a wall-clock latency bound. Context admission is one necessary check,
not by itself a proof of full generator correctness or completion.

## Two different context contracts

| Mode | Context needed | Information visible at a hole |
|---|---|---|
| `sequential` | Initial context + maximum accumulated execution-path cost | Source, prior questions/answers, resolved category acknowledgments, current question |
| `independent` | Initial context + maximum single-question/answer cost | Source and current question, including bounded constructor state when needed; no conversation replay |

Independent requests can reuse the **initial token prefix** in serving. They do
not retain previous question/answer KV. The existing session crops KV at the
common prefix. Schema conformance still follows from the deterministic runtime
and local masks; semantic equivalence to a conversation is **not** assumed.
For example, “add another field?” needs the handled/reserved names. That list is
included once and bounded by declared names, property capacity, and key-wire
allowances. Without it, identical independent questions can repeatedly ask for
already handled data. More general semantic dependencies, such as the identity
of an entity selected in an earlier answer, need further prompt contracts rather
than silently restoring the entire history.

## Static calculation

The compiler artifact lowers to a small cost IR:

```
Hole(prompt bound, answer allowance including EOS)
Sequence(children)       -> sum
Alternative(branches)    -> maximum of complete branch costs
Repeat(maximum, child)   -> maximum * child cost
```

This finds the most expensive path, not merely the deepest syntactic branch.
Ten sequential fields can cost more than four nested conditionals. Arrays and
dictionaries contribute their permitted iterations. Scalar lists/maps are one
grouped hole where the native executor groups them. Optional scalars/lists are
value-or-missing holes; a dependency promoting a field to required may expose a
different question sequence, which is also included.

Static reference procedures remain shared. Longest incoming path lengths are
propagated over their DAG before cost folding. A depth-30 binary reference test
represents 1,073,741,824 possible holes with 31 IR nodes; paths are not enumerated.
Sharing longest path-length bounds can overestimate correlations, safely.
Runtime filters may also remove menu alternatives or optional fields; the bound
does not solve another global feasibility problem to tighten those estimates.

## Prompt backend covered by the certificate

`static-short-questions-v1` uses fixed stems by native hole kind and role:

```
Field: /culture_lineage
Extract this value from the source. Answer with the JSON value only.
Restrictions: {"type":"string","minLength":0}
```

Categories additionally display stable indices and their actual semantic values.
Optional facts request a value or `{"missing":true}`; lists/maps request their
complete relevant contents. Source descriptions supply a deterministic leading
gloss. Shallow local assertions and matching requirements remain visible.
Rich schema structure remains in the initial schema when `schema_context=include`
and is enforced by the native runtime in either schema visibility mode.
Open-object construction questions include their handled/reserved key list once.
They do not repeat it as both unavailable keys and serialized excluded values.
Other accumulated exclusion lists are not replayed; the existing masks continue
to enforce them. Native semantic menus retain their actual values, including
structured option metadata when that is how the compiler represents a choice.

The separate `compact-questions-v1` renderer is another prompt candidate. It keeps
more original restriction text and deduplicates it. It is CPU-tested but does
**not** inherit the static backend's certificate. Arbitrary optimized template
bundles are rejected by certified generation until their bounds are implemented.
Frozen legacy generation remains available through `context_mode=None` and does
not claim context admission.

Fixed initial context and chat framing are encoded exactly. Unknown future
question contents use UTF-8 upper bounds, including escaped paths, stable-index
width, descriptions, local restrictions, semantic menus and acknowledgments.
These are converted to token bounds using pinned, audited tokenizer profiles:
byte BPE, NFC-normalized byte BPE, and Mistral's metaspace BPE. NFC expansion is
bounded using the installed tokenizer's canonical decomposition tables.
Unsupported/changed tokenizer or chat templates are refused explicitly.

Encoding uses fixed initial/framing segments plus each question. This deliberately
avoids relying on the false assumption that separately counted BPE strings have
the same length when concatenated and retokenized. Actual sampled answer token
IDs are retained exactly in sequential mode. Each call also checks the admitted
context reservation; a mismatch is an implementation invariant violation.

## API

```python
# Existing compile + tokenizer-link step; no GPU needed for admission.
handle = PreparedSchema.prepare(schema, vocabulary_path, tokenizer, vocab_size,
                                completion_policy=limits, mask_mode=2)

certificate = handle.preflight_context(
    task, source, context_limit=32768, model_id=model_id,
    mode="independent", schema_context="omit")

# Fresh per-document model session. Admission runs again against the actual
# session's tokenizer/window before starting the native generation session.
result = handle.generate_semantic(
    session, task, source, context_mode="independent", schema_context="omit")
```

The experiment `evaluate` entrypoint also accepts `context_mode`. Results record
the certificate and context-admission time separately. Rejections are classified
as `execution_configuration_rejection`, with `generation_ran=false`.

Errors:

| Code | Meaning |
|---|---|
| `CONTEXT_COMPLETION_UNCERTIFIED` | All-executions upper bound does not fit; no generation started |
| `CONTEXT_TOKENIZER_PROFILE_UNSUPPORTED` | Encoder/template has no audited bound |
| `STATIC_CONTEXT_TEMPLATE_BUNDLE_UNSUPPORTED` | Requested prompt bundle lacks this backend's contract |
| `UNSUPPORTED_CONTEXT_PLAN_OPERATOR` / `MISSING_CONTEXT_BOUND` | Cost lowering cannot certify this artifact |
| `CONTEXT_CERTIFICATE_INVARIANT_VIOLATION` | Actual prompt/allowance contradicts admission; implementation defect |

## CPU evidence

The focused suite below passes **74 tests** (2026-11-30).

- Native nested-conditional test chooses the long branch at four successive
  objects and resists EOS for the final value. All five holes finish, the output
  validates, and every actual prompt plus full hole allowance fits the certificate.
- Exact-boundary rejection happens before native runtime setup or any model call.
- Tests include wide/shallow objects, grouped arrays/maps, optional promotion,
  bounded collections, reference DAGs, impossible regex/length combinations,
  independent source preservation, and all four cached model tokenizers.
- Existing generation and experiment-runner regression tests remain passing.

On actual M255, with the original profile (`max_value_bytes=4096`, `max_items=16`,
`max_properties=16`, `max_key_bytes=128`, generic JSON depth 3), the new short
independent mode has a conservative bound of **10,932 tokens on Mistral7**, below
32,768. Sequential mode is rejected: unconstrained additional fields permit a
very large nested document and hundreds of thousands of bounded decisions.
That is a permitted worst case, **not** a prediction of output size or model work.
The corresponding Qwen8/Qwen14 independent bound is 10,901 tokens; Nemo is 6,100.
These include the bounded handled-key state. The earlier 9,266/9,235 prototype
bounds omitted that state and are superseded. Reproduce the saved CPU report with
`python -m experiments.analysis.context_admission_m255 --output NEW_RESULT.json`.

See `COMPACT_PROMPT_EXPERIMENT.md` for the agent's separate replay of 186 saved
M255 questions: about 25% fewer question-body tokens, with no semantic-accuracy
claim. Neither result is a new GPU generation experiment.

Run:
```
.venv-structured-gen/bin/python -m unittest \
  implementation.tests.test_context_admission \
  implementation.tests.test_context_plan \
  tests.test_compact_question_prompt \
  implementation.tests.test_semantic_question_generation \
  implementation.tests.test_resident_experiment \
  implementation.tests.test_experiment1_gpu
```

## Limits and next validation

This certifies context and existing local completion allowances, not a wall-clock
deadline, factual accuracy, GPU availability, or a formally verified implementation.
Conservative token bounds can reject executions that usually finish quickly.
Explicit schema maxima and minima can override completion-policy defaults; use
the **actual linked allowances**, not an assumed fixed allowance for every hole.

Before merging, evaluate short sequential versus independent questions on the
Mistral failure cases and Qwen controls, with frozen tasks, no retries, unchanged
conformance checking, and retained token-mass/timing measurements. Do not claim
semantic improvement from a shorter-prompt replay.

Future directions: per-model offline prompt auto-optimization with frozen,
deterministic deployed templates; explicitly bounded dependency summaries for
independent questions; tighter tokenizer-aware prompt bounds; formal verification
of plan-cost lowering and the context/completion contracts.
