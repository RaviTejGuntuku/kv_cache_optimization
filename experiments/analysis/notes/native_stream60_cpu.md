# Native JSON stream: frozen60 CPU reachability

This is a **CPU artifact and value-reachability audit, not a model evaluation**.
It supplies known reference values or saved outputs to the runtime; neither is a
learned prompt. It does not establish semantic accuracy or token-level completion.

## Results

Using the frozen 20261129 targeted60 bundles:

| Probe | Result |
|---|---:|
| Existing prepared artifacts | 52 of60 |
| Saved model documents accepted by new frontier | 52 of52 |
| Source-reference documents accepted by original runtime and new frontier | 51 of52 |
| No prior ours artifact | 8 of60 |

All60 reference documents independently satisfy their schemas. The one unreachable
reference is B-o60293: the old prepared artifact retains the256-byte string limit.
The new frontier accepts its saved (truncated) output, but this does **not** make that
output semantically correct. A new artifact with the new execution policy is needed.

The8 missing prior artifacts are M-eval-253,272,274,283,284,287,293 and T20.
M-eval-287 and T20 are explicit policy exclusions. This audit makes no compilation
claim about the other6; it deliberately uses existing artifacts without rewriting
schemas or retroactively replacing the old cohort.

## Defect found and fixed

The first audit passed33 artifacts and found19 setup failures. Stream preparation
incorrectly supplied a whole-document construction bound to the local string DFA
builder. M-eval-088, for example, has a103,494,875-byte document bound but a256-byte
allowance for each relevant scalar. The existing string helper rejected that global
bound. Commit58b409ecc uses each scalar's certified local capacity. A focused
regression retains a200,000,000-byte document bound and a4-byte local string limit.
The rerun accepts all52 existing artifacts. Both raw audit cohorts are retained.

## Commands and artifacts

```
.venv-structured-gen/bin/python -m experiments.analysis.native_stream60_audit \
  --output experiments/results/20261129_native_stream60_cpu_localcap
```

The output path must be new. The manifest records runtime binary and task-file
hashes; each result identifies its unchanged bundle and saved-output provenance.

- Initial evidence: experiments/results/20261129_native_stream60_cpu/
- Fixed evidence: experiments/results/20261129_native_stream60_cpu_localcap/
- Runtime tests:29 tests passed across test_runtime_prefix and test_runtime_session.

## Remaining implementation and verification gaps

- Token masks currently simulate registered vocabulary tokens across the native
  byte frontier. This preserves structural/value boundary crossing, but the
  vocabulary scan is a correctness implementation, not a performance result.
- The frontier reports a byte-completion lower bound. A tokenizer-specific
  completion certificate still needs to be linked; byte reachability alone cannot
  prove completion using an arbitrary tokenizer vocabulary and token allowance.
- Scalar DFAs and key/distinct-value suffix-capacity tables are prepared at native
  stream setup. These new tables are not yet persisted in the reusable bundle;
  disk/resident reuse measurements must not pretend this preparation is absent.
- All native plan operators now have frontier transitions, but the52 sampled
  successful documents are not an exhaustive soundness proof. Additional
  adversarial runs, current-compiler artifact coverage and model-backed semantic
  comparisons remain necessary.
