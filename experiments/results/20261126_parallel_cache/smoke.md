# Schema compilation cache measurement

CPU compiler/cache wall time only; single samples, not GPU request latency. Cold means empty process-local schema cache; OS file caches are not flushed.

Every successful second call returns an exactly equal serialized result. Timings include compiler/source hashing and artifact serialization or deserialization; initial calls also include launching and executing the native compiler.

Compiler SHA256: `73eef6cce74190a9a0e1bb32c39ee725216365888a8b8846c5bbcf549074995d`. Byte budget: 8192; numeric profile: `{'significant_digits': 16, 'min_order': -12, 'max_order': 12}`.

| Task | Status | Cold (ms) | Second (ms) | Cache hit |
|---|---|---:|---:|---|
| D13 | compiled | 1872.46 | 4.90 | True |
| benchmark-control-04 | compiled | 2091.02 | 4.37 | True |

Each task uses a fresh cache. These samples do not measure cross-schema mask reuse, generation, concurrent load, or persistent disk caching.
