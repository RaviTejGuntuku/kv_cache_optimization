# Remaining slow-source rechecks

Five unchanged sources, frozen compiler, same 8,192-byte document limit, numeric profile and 128 recursive-call allowance. No automatic timeout. Manual interruptions remain unresolved, never rejected.

| Source | Outcome | Seconds | Maximum observed RSS |
|---|---|---:|---:|
| BSI-Bund_secvisogram_metadataSchema.json | compiled | 14.12 | unobserved |
| Github_ultra/o21137 | unresolved | 649.06 | 1214 MiB |
| Kubernetes/kb_1161_Normalized | compiled | 25.36 | 413 MiB |
| JsonSchemaStore/cloudformation | unresolved | 346.22 | 727 MiB |
| Github_ultra/o21135 | deferred | — | unobserved |

RSS is sampled every ten seconds; it may miss peaks or short-lived processes. Results establish compilation only, not runtime or semantic success. `metadata.json` records source and compiler identities. `results.jsonl` records outcomes; raw results are losslessly gzip-compressed in each case directory.

- Github_ultra/o21137: Manually interrupted after approximately eleven minutes with no result and repeated regular-language/hash/closure profile. RSS was oscillatory, not a memory-limit rejection. Stopped to obtain nonduplicate whole-schema evidence; source remains unresolved.

- Github_ultra/o21135: Deferred without a compiler attempt because it repeats the same bounded word-count regex bottleneck as unresolved o21137; no rejection or unsatisfiability claim.

- JsonSchemaStore/cloudformation: Manually stopped at the implementation checkpoint after approximately six minutes and two repeated regular-language/hash profiles, with stable sub-GB RSS. No memory-limit or automatic timeout policy was applied; whole-schema compilation remains unresolved. Repeated string-domain preparation is a next optimization hypothesis, not a measured fix.
