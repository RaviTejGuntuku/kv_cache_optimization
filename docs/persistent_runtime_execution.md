# Persistent document execution

The live driver now retains one native generator process per document. The
compiler still produces the same versioned artifact. The generator loads and
checks it once, executes deterministic structure, and blocks for an answer only
at a semantic hole. The native call stack, enclosing budgets, collection state
and committed values remain live while the model answers. No prior answers are
replayed and no schema is recompiled at the handoff.

```text
schema -> OCaml compiler -> checked artifact
                                |
                        native execution stack
                                |
              deterministic structure -> hole request
                                ^             |
                                |      prompt + value mask
                                |             |
                          typed answer <- learned filler
                                |
                   next hole or final JSON / error
```

## Protocol

Run `schema-runtime ARTIFACT --interactive`. Standard output contains one JSON
event per line. A `need_input` event retains the existing kind, path, option or
value domain, byte reservation, committed context and zero-based answer index.
The caller sends exactly one JSON-encoded answer on standard input and flushes.
The generator validates it using the same code as diagnostic replay, then
continues from that call site. Exact-number and structured-value codecs still
transport JSON text in a string when the decision specifies that codec.

A final `success` event contains the completed JSON value and byte count; a
terminal `error` contains the existing failure code. Malformed answer JSON
produces `MODEL_OUTPUT_INVALID`. EOF while awaiting an answer produces
`INPUT_ERROR`. No repair, fallback witness or answer retry is introduced.
Success does not require an extra model-generated terminator after the final
hole. Model EOS still terminates each individual hole answer.

`RuntimeSession` owns the subprocess. Normal completion allows it to exit;
exception, model failure or hole-limit exhaustion closes the session with bounded
cleanup. `live_pilot.execute` uses interactive execution by default. Its
`runtime_mode='replay'` option preserves the previous diagnostic path for
equivalence checking. This is sequential execution, not parallel hole filling.

## Evidence and remaining work

Tests compare every native request and terminal result against replay for
conditional choices, matching/unique arrays, typed extra keys, tuples and exact
large integers. The original score-extraction task produces an identical full
prompt/answer trace in both modes. Failure, cancellation, malformed artifacts,
stream closure and deterministic no-hole completion are covered.

The full Python suite passes **267 tests** (79.775 seconds). After tightening
normal-exit cleanup, five focused session tests pass; 16 session/tuple/presence
tests also pass with AddressSanitizer and UndefinedBehaviorSanitizer enabled.
Raw local logs and the CPU handoff diagnostic are in
`experiments/results/pilot_20261126_persistent_runtime/`.

This removes repeated native process startup, artifact checks and plan replay.
It does not remove model calls, prompt construction, serialization of committed
context, or dynamic token-mask preparation. The workbench's manual and learned step APIs also retain one native process
per session; completion, failures, eviction and server shutdown close it.
Production SGLang integration remains separate work. The frozen v24 GPU comparison predates this change.

The CPU diagnostic compiles once, supplies identical Boolean choices, verifies
all events agree and independently validates the final document. It alternates
mode order over three repetitions at 16/64/128 holes. It measures local Debug
runtime handoff overhead, not learned-model throughput or a baseline-decoder
comparison. The first timing file (`cpu-handoff-contended.json`) overlapped a
sanitizer build and is excluded; `cpu-handoff.json` is the subsequent isolated
run after the build and tests finished.

The workbench integration passes 21 workbench/session tests, including retained
process identity across answers and cleanup after eviction or invalid input.
Another 25 workbench/numeric-profile tests pass.
