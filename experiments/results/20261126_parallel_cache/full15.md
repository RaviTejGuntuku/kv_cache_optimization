# Schema compilation cache measurement

CPU compiler/cache wall time only; single samples, not GPU request latency. Cold means empty process-local schema cache; OS file caches are not flushed.

Every successful second call returns an exactly equal serialized result. Timings include compiler/source hashing and artifact serialization or deserialization; initial calls also include launching and executing the native compiler.

Compiler SHA256: `73eef6cce74190a9a0e1bb32c39ee725216365888a8b8846c5bbcf549074995d`. Byte budget: 8192; numeric profile: `{'significant_digits': 16, 'min_order': -12, 'max_order': 12}`.

| Task | Status | Cold (ms) | Second (ms) | Cache hit |
|---|---|---:|---:|---|
| D13 | compiled | 1587.32 | 4.43 | True |
| benchmark-control-04 | compiled | 958.81 | 2.66 | True |
| benchmark-stress-35 | compiled | 1085.18 | 5.31 | True |
| benchmark-control-13 | compiled | 2783.64 | 3.69 | True |
| benchmark-stress-12 | compiled | 735.60 | 19.27 | True |
| benchmark-control-03 | compiled | 774.17 | 3.65 | True |
| benchmark-control-09 | compiled | 803.81 | 2.67 | True |
| benchmark-stress-26 | compiled | 1794.45 | 21.36 | True |
| T02 | compiled | 1484.90 | 4.89 | True |
| T05 | compiled | 1714.10 | 3.54 | True |
| T06 | compiled | 861.90 | 2.38 | True |
| T08 | compiled | 2975.43 | 5.90 | True |
| T10 | compiled | 945.31 | 3.75 | True |
| T11 | compiled | 2197.39 | 3.92 | True |
| T18 | compiled | 12161.24 | 7.83 | True |

Each task uses a fresh cache. These samples do not measure cross-schema mask reuse, generation, concurrent load, or persistent disk caching.
