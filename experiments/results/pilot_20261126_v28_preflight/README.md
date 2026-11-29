# v28 GPU-task preflight

This is CPU readiness evidence, not learned generation or a baseline comparison.
The compiler/runtime source checkpoint is `1992c9c2`; exact binary hashes and
manifest hashes are recorded in each report.

| Set | Tasks | Compiled generation cases | Expected compiler errors | Valid fixtures reachable | Invalid fixtures blocked/unreachable |
|---|---:|---:|---:|---:|---:|
| Unchanged primary benchmarks | 24 | 19 | 5 | 22 | 55 |
| Supplemental | 6 | 6 | 0 | 6 | 8 |
| Total | 30 | 25 | 5 | 28 | 63 |

All 91 probes agree with the expected dispositions. Supplemental tasks comprise
five unchanged whole schemas plus one explicitly extracted D12 subschema, all
with authored requests. Do not count the extracted case as whole-D12 acceptance.

- `primary.json` and `supplemental.json`: compiler outcomes, per-probe native results,
  origins, limits and binary/manifest identities.
- `harness-regression.log`: 18 manifest, comparison and semantic-reporting tests pass.

Preflight found five missing target_outcome fields in the previously prepared
supplemental manifest. These are now explicit; loading rejects missing outcomes
before model loading. The new extracted task retains a hashed parent snapshot,
source pointer and inherited Draft-07 dialect. Loader checks prevent changing the
extracted schema while still presenting it as that extraction.

Run on the GPU host after building matching Linux v28 binaries using the commands
in docs/v26_corpus_smoke/README.md. No GPU session was started for this checkpoint.
