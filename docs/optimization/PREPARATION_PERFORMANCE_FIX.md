# December 9: slow token-policy preparation

## Resource contract

Hole caps and request admission operate in **tokens of the pinned tokenizer**. The GPU configuration remains 4,096 tokens per hole including EOS, eight tokens of context headroom, BF16, deterministic greedy seed 0, reasoning disabled, and the same prompt sequence. No independent byte budget, smaller hole cap, reduced schema, or timeout-based refusal was introduced.

Byte automata and byte-length capacities are internal representations of JSON languages. Their maximum wire envelope is derived from the token cap and tokenizer's longest decoded token. That representation must not be mistaken for the user-facing budget. Dynamic prompt bounds remain conservative tokenizer-aware upper bounds; these edits do not claim exact admission coverage or prove a rejected request unsatisfiable.

## Evidence and cause

The stopped Qwen4 run spent 338–457 seconds preparing several schemas before context admission rejected them without generation. Qwen8 showed the same issue. CPU stack samples for M-eval-088 land in `completion_certificate._dfa_histogram`, called for open-record key capacities. An interrupted 64.9-second CPU profile spent 62.4 seconds in that function, including over 223 million saturated-addition calls. This is computation before generation, not repetitive LLM output.

The old recurrence visits every possible byte label at every length in the tokenizer-derived wire envelope, even after its entire capped state vector becomes constant. Large, repeated integer histograms also incur avoidable Python JSON serialization and deep-copy overhead.

## Exact operational fixes

1. Group transitions by destination, retaining byte-label multiplicity. Saturated addition of nonnegative counts is unchanged.
2. Detect equality of the **entire state vector** after one recurrence step. A deterministic fixed point has exactly the same capped count at every remaining length; fill that tail directly. Equal accepting totals alone are insufficient, and periodic languages must remain periodic.
3. Serialize homogeneous exact-integer arrays through Python's C JSON encoder with the same compact spelling. Decimal values, Unicode handling, field order, and non-integer lists retain their existing paths.
4. Normalize mask registry keys with a top-level copy: normalization only removes/changes top-level fields, so copying nested read-only automata is unnecessary.

No masks, schema alternatives, prompts, token limits, or numerical admission bounds are intentionally changed. This fix speeds existing preparation; moving request admission before mask preparation is not implemented here.

## Validation

Differential tests compare every histogram entry with the old recurrence on 100 seeded automata at five saturation values. Separate tests cover periodic languages, equal accepting totals with different state vectors, large saturated tails, invalid transitions, and exact integer/Decimal/Unicode serialization. The initial combined regression run passed 53 tests; a further 20 targeted tests passed after removing the registry-key deep copy.

Local M-eval-088 preparation with the first two fixes completed in 17.44 seconds without profiling. The Mac timing and earlier GPU-host timing are different hardware and do not establish a matched speedup. A five-schema CPU check verifies token-unit admission and compares the original context certificates; its results live under `experiments/results/schemamason-preparation-fix-20261209/`. GPU rerun requires its smoke gate and preserves all partial old measurements as a separate cohort.

## Partial run preserved

User-requested stop confirmed both pods EXITED: Qwen8 jnlebmmkco14e2 and Qwen4 bhi27qtzdu3i75. Final guard syncs verified zero remaining differences. The old run has 16 and 29 completed cells respectively; current reserved cells were interrupted by the explicit stop, not retried silently. Evidence: `experiments/results/schemamason-qwen-final-20261209/user-requested-stop.json` and per-pod raw directories. User had explicitly disabled automatic guards and accepted continued billing; manual stop used maintained lifecycle tooling.

Final checkpoint: 64 regression tests passed. Five actual-Qwen-tokenizer CPU checks preserve the original required_context_tokens and admission outcomes exactly: M088 16.75s, M086 16.71s, M368 16.09s, M364 24.69s, and admitted M140 2.94s. These are Mac preparation measurements; matched GPU-host validation is separately gated. Fresh two-A100 cohort uses experiments/results/schemamason-preparation-fix-20261209.
