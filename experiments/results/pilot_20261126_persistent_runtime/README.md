# Persistent runtime CPU checkpoint

Runtime implementation commit: `9af06683`. Compiler includes finite-conjunct
filtering (`93d2d235`). This is a local macOS Debug build, not a GPU or serving
throughput comparison.

| Holes | Replay median seconds | Persistent median seconds | Native processes per document |
|---|---:|---:|---|
| 16 | 0.098088 | 0.007804 | 17 vs 1 |
| 64 | 0.468925 | 0.015602 | 65 vs 1 |
| 128 | 1.192803 | 0.037451 | 129 vs 1 |

Three repetitions per size/mode, alternating order. Compilation is excluded;
process startup, answer transport and final cleanup are included. Every paired
run has identical request/result hashes and independently valid final JSON.
These Boolean-array diagnostics isolate native execution overhead. They do not
measure semantic quality, learned-model latency or production throughput.

Reproduce with:

```sh
.venv-structured-gen/bin/python -m implementation.benchmark_runtime_session --output /tmp/cpu-handoff.json
```

`cpu-handoff.json` records raw timings and executable/source hashes.
`cpu-handoff-contended.json` is an excluded initial run that overlapped a
sanitizer build. The reported run started after that build and its tests ended.

`full-regression.log`: 267 passing tests, 79.775 seconds.
`sanitizer.log`: 16 passing session/tuple/presence tests with ASan/UBSan,
35.290 seconds. Five session tests were also rerun after normal-exit cleanup.
The frozen v24 GPU run does not contain this later implementation.
