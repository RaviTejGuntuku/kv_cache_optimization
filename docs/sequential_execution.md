# Running the sequential hole protocol

The implementation uses `sequential-holes-v1`. The compiler and native runtime
still own schema domains and acceptance. One document uses one conversation and
one resident model Session; subsequent turns reuse its common token/KV prefix.
This implements local Transformers KV reuse, not an SGLang/vLLM serving integration.

## One schema and task

```sh
PYTHONPATH=. .venv-structured-gen/bin/python -m implementation.sequential_run \
  --schema /path/schema.json \
  --task 'Extract the requested fields from the supplied source.' \
  --source /path/source.txt \
  --model Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --mask-mode 2 \
  --output /path/new-result.json
```

Model generation requires an authorized GPU session; this command does not provision
one. Strict preparation is the default. `--compile-only` checks the static plan
without loading a model; it explicitly does **not** certify tokenizer linking.
Strict generation has no aggregate answer-token cap or hole-count cutoff. Each
hole receives an independent completion allowance. Model context and
`--request-seconds` remain operational limits. `--legacy-budgets` selects the
historical implementation, where `--answer-tokens` controls a shared budget.
Existing result files cannot be overwritten; failures are never retried.

| `--mask-mode` | Behavior |
|---|---|
| `0` | No token mask. Native runtime still validates answers before advancing. |
| `1` | Response syntax/basic types, not schema value-domain restrictions. |
| `2` (default) | Full hole constraints with bounded completion after successful strict preparation. Uncertified plans are rejected before generation. |

All modes receive identical questions and restrictions. Option indices are mapped
by the runtime, not treated as document values. Changing the mode never weakens
the compiler's schema or the final independent validator.

The initial task/source/reference schema appears once, accompanied by an explicit
instruction that the engine constructs the document. Each next user message is a
typed question with its description, options and effective restrictions. Prior
answers remain in history; no separate initial reasoning pass or copied reasoning
transcript is inserted. Backend thinking is disabled for this first protocol.

## Headroom comparison entry point

```sh
PYTHONPATH=. .venv-structured-gen/bin/python -m implementation.headroom_replay \
  --model Qwen/Qwen3-8B --systems ours --tasks benchmark-stress-35 \
  --hole-prompt-interface sequential-holes-v1 --mask-mode 2 --strict-completion \
  --experiment-id sequential-mask-comparison-v1 \
  --output /path/new-comparison --dry-run
```

Remove `--dry-run` only inside an authorized GPU environment. Run modes 0, 1 and 2
as separate configurations; attempt identity includes mode and instrumentation.
Old `full` and `concise-v1` interfaces remain solely for reproducibility and are
not the new sequential protocol. Baseline methods retain their prior protocol;
this entry point does not pretend the baseline conversation is the same as ours.
`--strict-completion` opts the comparison runner into the new preparation contract;
it requires the sequential interface and a new experiment ID. It removes our
aggregate answer-token budget and records the completion manifest. Baseline cells
and historical runs without that flag retain their original configuration.

## Strict preparation and completion

`completion_certificate.py` adds explicit default structural/value limits and
derives a plan-wide size bound. `aot_masks.py` links all reachable native mask
domains to the vocabulary, prepares syntax controls when requested, and seals the
registry before the first generated token. A later compile attempt is rejected.
Exclusions use prepared suffix capacities and a per-hole excluded-value trie;
they do not build a fresh token graph or completion DP during generation.

Default policy: at most 16 items for otherwise unbounded arrays, 16 generated
object members (or enough for declared slots), 128 key-wire bytes, and 128 recursive
calls. Otherwise unbounded scalar holes use a 256-byte wire allowance. Explicit
finite schema domains remain authoritative, so 256 is **not** a universal byte
ceiling. Limits apply to lowered construction plans, never by rewriting `if`,
`not`, `contains`, or `oneOf` predicates. The original schema and separate
generation policy are saved in results.

Strict linking currently requires every single-byte fallback token. Unrestricted
JSON holes, unrecognized plan operators, unproved/pruned alternatives, and bounds
exceeding the native representation ceiling are rejected. This is narrower than
legacy compiler acceptance; a compiler success alone is not strict admission.

Mode 2 completion is conditional on a functioning backend with sufficient context
and operational resources. Context exhaustion is `CONTEXT_LIMIT_EXCEEDED`.
An empty admitted mask or exhausted certified allowance is
`COMPLETION_INVARIANT_VIOLATION`, a bug rather than expected model behavior.
Modes 0/1 are experimental controls and do not carry the completion guarantee.
No formal verification or new GPU performance result is implied by local tests.

## Measurements and boundaries

Per-hole traces/calls include exact prompts, conversation history, token counts,
finish reasons, common cached prefix length, work-counter deltas and mask metrics.
Mass is measured after temperature but before mask/top-k/top-p. Full mode also
evaluates the syntax mask on the identical prefix. Sum, mean, maximum, blocked
argmax counts and per-step values are retained. `--no-mask-mass` disables this
diagnostic for timing runs; its instrumentation overhead must not be presented as
production throughput.

The strict manifest separately records `prepare_seconds` for AOT linking.
The replay runner's existing `T_final` includes this preparation before its first
model call; it is **not** decode-only latency. Keep that distinction when comparing
cold preparation, generation, and repeated executions.

## Local verification (2026-11-28)

- Full Python regression discovery: **810 tests passed** in 305.502 seconds.
- OCaml `dune runtest` passed; native C++ targets built successfully.
- Final strict integration suite: **9 tests passed**, using the real compiler,
  runtime and masks with scripted token scores. It covers forced regex suffix/EOS,
  uniqueness, matching counts, dictionary exhaustion, conditional semantics,
  structured syntax shadows, 70 sequential holes, and random legal trajectories.
- Strict replay opt-in and integration checks passed. No GPU model run or latency
  comparison was performed for this implementation checkpoint.

The scripted sampler deliberately avoids EOS whenever a continuation is legal;
the random variant selects among legal tokens using seeded random scores. These
are engine completion tests, not measurements of model quality or a formal proof.

The full/syntax subset assertion detects incompatible mask implementations.
Unmasked removed mass is zero by definition. Weak-mode inadmissible responses
stop the document, without repair. A valid prefix at token/context exhaustion is
not accepted as a completed response.

This change does not expand schema feature coverage or prove all existing masks
complete with respect to every JSON spelling. Native masks retain their declared
numeric/byte/representation limits. Structured syntax masks currently reuse the
existing XGrammar dependency; they are an experimental control, not a claim that
the native runtime was reimplemented using XGrammar. GPU measurements are needed
to establish actual cache savings, model quality and latency.
