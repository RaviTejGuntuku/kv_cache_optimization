# Full-context timeout rerun

Follow-up to `20261020T034017Z__schema_json_study`, restricted to its six FULL deadline records:

- Qwen3-4B: o90404-array.
- Qwen3-8B: o69520-array, o90404-array, AbsaOSS ScAPI array.
- Qwen3-14B: o69520-array, AbsaOSS ScAPI array.

Each model cohort preserves the original prompt, token IDs, model revision, schema, and seed. `retry_of` identifies the original record. Only FULL is scheduled (`policies=[]`, one scheduling budget). No generated-token ceiling, no eviction, no constrained decoding. Existing engine uses greedy argmax, BF16, eval mode, and SDPA. GPU zero-eviction equivalence checks precede measurements. Greedy alone does not guarantee identical outputs across hardware/software; compare original and rerun token prefixes locally.

Each case may run for 1,200 seconds, ending earlier on EOS or the model native position limit. Total billed-session guard: three hours including setup; measurements/watcher end 15 minutes before that guard deadline. This is a longer-budget repeat, not a guarantee of successful completion. Preserve original results and distinguish deadlines/native position limits from syntax/schema failures. Independently report already-provable prefix violations when appropriate.

Run the existing `benchmarking.grammar_headroom.study` with this directory, phase core, and a new result directory. The existing Mac `watch_study` syncs and verifies raw files, exports analysis locally, and stops the pod after completion. No analysis on GPU. Keep the previous study on port 8766; serve the retry on port 8768 once a local export is present.
