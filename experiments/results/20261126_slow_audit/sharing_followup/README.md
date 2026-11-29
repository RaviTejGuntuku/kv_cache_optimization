# CloudFormation followup after DFA artifact sharing

Used the unchanged `../followup/case-5/schema.json` with the original 8192-byte budget, 128 recursive-call allowance and numeric profile (16 significant digits, orders -12 through 12). Compiler/input hashes are recorded in `result.json`.

**Unresolved**, manually stopped after 43.75 seconds when physical memory footprint became unreasonable on the 8 GB Mac. Sampling observed 5.3 GB around 20 seconds; final accounting reported 6,711,432,472 bytes peak footprint (only 1,020,887,040 bytes peak resident memory due to compression). No automatic compilation deadline or schema rejection was applied.

The profile now identifies `Json.to_raw` / list copying and garbage collection during final serialization, after the earlier Emit hotspot. Zero artifact bytes were emitted, so native artifact validation/execution and a whole-schema artifact-size comparison are unavailable. The prior stopped attempt peaked at13.03 GB; these different manual stop points do not establish a peak-memory improvement.

A next candidate optimization is streaming exact JSON serialization without first allocating a complete duplicate Yojson.Raw tree. This is a hypothesis, not an implemented fix; the residual full artifact size remains unknown. No compiler/runtime source edits or GPU changes were made during this followup.
