# Native prepared-mask cache diagnostic

Local Apple M3 CPU, **Debug build**. One cold compile and two repeated alias compilations within the same mask-server process. No GPU measurement or model generation.

| Operation | Seconds |
|---|---:|
| First compile, cache miss | 27.3866 |
| Compile after domain alias drop, cache hit | 0.1525 |
| Compile after another alias drop, cache hit | 0.1562 |
| First session start | 0.003190 |
| Subsequent session starts | 0.000168–0.000474 |

The prepared domain is the standalone scalar pattern extracted from stress-35. Each session has 256 tokens and 7,959 bytes; the domain is prepared for 8,192 bytes. These timings include request serialization, transport, response parsing, and native work. The first compile can include residual server/vocabulary startup. Schema compilation is outside the timer. Mask cache identity, binary, frozen compiler, vocabulary and schema hashes are recorded in `measurement.json`.

`measurement.stdout` preserves the exact completed tool output; timings were not rerun. `measure.py` preserves the original script, including its temporary compiler/schema paths. `schema.json` and `mask-spec.json` preserve its inputs; the latter was regenerated with the identical frozen compiler solely to record the specification hash.

Ordinary session starts already reuse the prepared byte-budget distance tables. This change adds native LRU retention across dropped/recreated aliases; Python's existing permanent domain dedup already avoids repeated construction while its aliases remain registered. Cache retention is bounded by entry count, not a global memory limit. Active aliases and sessions keep independent references after eviction.
