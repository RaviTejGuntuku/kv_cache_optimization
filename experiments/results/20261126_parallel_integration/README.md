# Parallel implementation checkpoint — November 26

Agents used disjoint ownership: OCaml compiler and native tests; C++ mask server and one new Python test file; Python schema cache/adapter and dedicated tests. The coordinator owned the comparison harness, its tests, README, and this integration directory. A follow-up assigned JSONformer adapter files to the finished cache agent; no shared-file edits overlapped.

## Completed changes

- Successful compiled schemas are cached by exact source, compiler content, and all compilation limits. Bounded LRU: 128 entries /64 MiB serialized data; no disk persistence.
- Prepared native masks can be reused across dropped/recreated aliases. Immutable prepared domains are shared; mutable sessions remain isolated. Native retention and Python domain aliases each default to 32 entries. This does not impose a global byte cap on live masks.
- Four of six previously identified compiler-gap schemas now compile. The remaining two reach documented conditional/open-record uniqueness boundaries; no policy weakening was introduced. See [six-source outcomes](../20261126_parallel_compiler/README.md).
- Generation limits are configurable and recorded. Comparison compilation caching defaults off, with explicit shared mode and hit counters. JSONformer now receives the same configured context allowance. Larger budgets have not yet been run on GPU.

## Evidence

[Compiler-cache measurement](../20261126_parallel_cache/full15.md): all 15 repeated compilations hit; exact artifacts match. Sum local cold compilation 32.86s versus cached 0.095s. Single samples under concurrent development load, not GPU latency or a statistically controlled performance study.

[Native-mask diagnostic](../20261126_native_cache/README.md): first preparation 27.39s, subsequent alias preparations 0.153–0.156s. Local CPU Debug build; this benefit is for retained prepared domains, not first encounters. Session starts already reuse completion tables.

`cached-runtime-replay.json`: all 15 saved GPU hole-response sequences replay successfully through the current runtime with both fresh and cached compilation. Every resulting document validates and equals its original value. This is 30 scripted CPU executions, not 30 new model generations. `replay_cached_runtime.py` is the reproducible script.

`context-tests.log`: 16 focused tests pass, including the added JSONformer context-limit tests and harness configuration checks. Native OCaml build/tests passed separately. The combined Python regression output is in `python-tests.log`: 543 cases, initially 541 pass and two fail because tests construct `HoleMasks` without its initializer. The configured fallback was eagerly evaluated even when a decision supplied its own domain byte limit. That fallback is now lazy; affected modules plus cache/context/harness tests are rerun in `targeted-rerun.log`: all 50 pass, including both initially failing tests. The initial failure log is retained. No constructor policy or allowed token language changed in this fix.

## Remaining work

First-time mask preparation, repeated model context/prefill, production serving integration, unresolved slow compiler cases, and broader frozen benchmark evaluation remain. Cache hits alone do not establish an end-to-end performance advantage. The initial 15-task GPU results remain unchanged and retain their prompt-sensitivity caveats.
