# Native stream masks and a byte-fallback completion bound

The saved Qwen3 vocabulary contains151,936 entries and all256 single-byte fallback
tokens, excluding EOS. Registered vocabulary tries now share transitions for token
prefixes. Tokens may span scalar, punctuation and container boundaries; the native
frontier retains every viable constructor continuation until bytes distinguish it.

## Completion claim and its assumptions

Let B be the remaining declared document-byte allowance. If:

1. the frontier retains only prefixes with a feasible completion within that allowance;
2. every byte has a non-EOS single-byte token;
3. empty non-EOS tokens are masked, and EOS is legal only for a complete document;

then B+1 is a safe remaining model-token bound, including final EOS. Every non-EOS
selection consumes at least one byte. Single-byte fallbacks encode any feasible
suffix without needing a new tokenization search. Runtime-inserted deterministic
bytes only decrease the remaining allowance. This argument does not prune feasible
semantic alternatives or force a shortest witness.

This is a conditional argument about the implemented byte-frontier invariant,
not a completed formal verification. CPU tests compare trie masks with direct
cross-boundary token simulation and use a selector that avoids completion whenever
another legal token remains; it finishes with schema-valid values within this bound.

**The bound may be much larger than model context or an experimental deadline.**
Some old artifacts describe worst-case document sizes above100million bytes. A
B+1 certificate does not promise completion within an arbitrary smaller token cap,
context window or wall-clock limit. Those remain explicit operational failures.
A useful tighter bound requires an explicitly declared document execution limit;
it must not silently discard alternatives under the original larger limit.

## Native interface

`register_vocabulary` accepts `vocabulary` (byte arrays) and `eos_id` or `eos_ids`.
The caller must identify EOS correctly; those entries are excluded from single-byte
coverage. The response includes `single_byte_coverage` and
`completion_token_upper_bound` (null if coverage is insufficient). Subsequent mask
responses report the bound for the current prefix. The caller still handles EOS
separately using `can_finish`; raw vocabulary-mask booleans describe byte tokens.

## CPU measurements

Files: experiments/results/20261129_native_stream_mask_cpu/{linear,trie}.json.
Same saved artifacts,151,936-token vocabulary and3 repeated masks per prefix.
These are CPU wall times including JSON IPC, not GPU generation latency.

| Task / initial frontier | Linear scan median | Trie median |
|---|---:|---:|
| M-eval-140 / constrained identifier |70.1ms|6.5ms|
| M-eval-176 / unrestricted string |1347.6ms|556.4ms|
| B-kb_97_Normalized / structural choice |155.1ms|5.9ms|

Legal-token counts are identical between the two implementations:10,147055 and8,
respectively. The unrestricted-string case remains too expensive for a performance
headline. Further lexical transition reuse is worthwhile, but these measurements
must not be presented as model-backed end-to-end results or completed optimization.
