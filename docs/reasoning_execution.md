# Reasoning execution

The standalone sequential runner accepts `--reasoning` / `--no-reasoning` (default off), independently of `--mask-mode 0|1|2`. Replay accepts the same switch; explicit changes require a named experiment and produce distinct attempt IDs. Omission preserves historical replay settings.

For Qwen, each hole uses the native thinking template. Reasoning is unmasked and ends at the tokenizer's `</think>` boundary. The final answer then receives the selected hole mask and its unchanged answer allowance. Only that final answer is interpreted by the deterministic generator. Actual conversation tokens, including reasoning, remain in the prefix for KV reuse; reasoning is not copied into another prompt.

An optional positive `--reasoning-tokens` caps reasoning per hole. By default, enabled reasoning is bounded by the request deadline and model context capacity, not a separate token cap. Failure to reach the boundary is an explicit failure, never a retry or a partially accepted answer. Reasoning and answer token counts/timings are recorded separately. The baseline reasoning switch applies before whole-document generation.

CPU tests verify control flow, masks and token history. GPU evaluation is still needed to measure model behavior and performance.

## GPU sizing for Experiment 1

Twelve tasks, six configurations (ours masks 0/1/2 and three baselines), and reasoning off/on yield 144 attempts. The configured generation time caps total 9.4 GPU-hours if every attempt reaches its cap, excluding setup. This is a ceiling calculation, not a forecast. Start with one GPU and a representative pilot; use measured durations to decide whether a second GPU is useful. Eight GPUs are not required for correctness or implementation.
