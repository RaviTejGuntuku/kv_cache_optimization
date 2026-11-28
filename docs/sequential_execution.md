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
  --answer-tokens 16384 \
  --output /path/new-result.json
```

Model generation requires an authorized GPU session; this command does not provision
one. `--compile-only` checks compilation without loading a model or using a GPU.
`--answer-tokens 0` removes the artificial aggregate token cap; model context,
declared generation limits, and `--request-seconds` still apply. No hole-count cap
is added. Existing result files cannot be overwritten; failures are never retried.

| `--mask-mode` | Behavior |
|---|---|
| `0` | No token mask. Native runtime still validates answers before advancing. |
| `1` | Response syntax/basic types, not schema value-domain restrictions. |
| `2` (default) | Native full hole constraints. Fails explicitly with `FULL_HOLE_MASK_UNAVAILABLE` if an old hole has only a syntax fallback. |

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
  --hole-prompt-interface sequential-holes-v1 --mask-mode 2 \
  --experiment-id sequential-mask-comparison-v1 \
  --output /path/new-comparison --dry-run
```

Remove `--dry-run` only inside an authorized GPU environment. Run modes 0, 1 and 2
as separate configurations; attempt identity includes mode and instrumentation.
Old `full` and `concise-v1` interfaces remain solely for reproducibility and are
not the new sequential protocol. Baseline methods retain their prior protocol;
this entry point does not pretend the baseline conversation is the same as ours.

## Measurements and boundaries

Per-hole traces/calls include exact prompts, conversation history, token counts,
finish reasons, common cached prefix length, work-counter deltas and mask metrics.
Mass is measured after temperature but before mask/top-k/top-p. Full mode also
evaluates the syntax mask on the identical prefix. Sum, mean, maximum, blocked
argmax counts and per-step values are retained. `--no-mask-mass` disables this
diagnostic for timing runs; its instrumentation overhead must not be presented as
production throughput.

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
