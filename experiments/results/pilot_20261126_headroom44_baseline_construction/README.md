# Original44 CPU construction comparison

All source schemas are unchanged and byte-hash verified. This table combines the latest own compiler audit (`pilot_20261126_headroom44_closed_key_partition`) with this baseline run. The raw baseline rows retain the earlier own-compiler snapshot they were launched with; only the separately identified latest audit is used in this table.

| System | Accepted / constructed | Rejected |
|---|---:|---:|
| Our compiler | 22 | 22 |
| XGrammar fixed order | 43 | 1 |
| XGrammar any order | 43 | 1 |
| llguidance strict | 24 | 20 |
| Unconstrained | N/A | N/A |

These are **not conformance or model-completion scores**. Baseline construction can succeed while constraints are weakened. Our result includes AOT construction of a generation plan, with bounds recorded in the compiler audit. Both XGrammar modes reject the backreference regex case (stress38). No backend hit the 60-second measurement timeout.

See the [original PII enforcement counterexample](../pilot_20261126_headroom35_exclusivity/README.md) for independently checked valid/invalid instances and actual mask replay. No fresh GPU/model generation was performed.

| Schema | Our compiler | XGrammar fixed | XGrammar any | llguidance |
|---|---|---|---|---|
| benchmark-stress-10 | UNSUPPORTED_DIALECT | constructed | constructed | constructed |
| benchmark-stress-25 | UNSUPPORTED_COMBINATION | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-26 | CONSTRUCTION_UNAVAILABLE | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-27 | CONSTRUCTION_UNAVAILABLE | constructed | constructed | constructed |
| benchmark-stress-28 | accepted | constructed | constructed | constructed |
| benchmark-stress-29 | accepted | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-30 | UNSUPPORTED_DIALECT | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-31 | UNSUPPORTED_COMBINATION | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-32 | UNSUPPORTED_DIALECT | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-33 | CONSTRUCTION_UNAVAILABLE | constructed (warnings) | constructed (warnings) | constructed |
| benchmark-stress-34 | accepted | constructed | constructed | constructed |
| benchmark-stress-35 | accepted | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-12 | CONSTRUCTION_UNAVAILABLE | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-20 | CONSTRUCTION_UNAVAILABLE | constructed | constructed | backend_error |
| benchmark-stress-36 | UNSUPPORTED_COMBINATION | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-37 | UNSUPPORTED_COMBINATION | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-38 | CONSTRUCTION_UNAVAILABLE | backend_error | backend_error | backend_error |
| benchmark-stress-39 | CONSTRUCTION_UNAVAILABLE | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-40 | UNSUPPORTED_COMBINATION | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-41 | accepted | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-42 | UNSUPPORTED_DIALECT | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-43 | UNSUPPORTED_DIALECT | constructed | constructed | constructed |
| benchmark-stress-44 | CONSTRUCTION_UNAVAILABLE | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-stress-45 | accepted | constructed | constructed | constructed |
| benchmark-control-01 | accepted | constructed | constructed | constructed |
| benchmark-control-02 | accepted | constructed | constructed | constructed |
| benchmark-control-03 | accepted | constructed | constructed | constructed |
| benchmark-control-04 | accepted | constructed | constructed | constructed |
| benchmark-control-05 | accepted | constructed | constructed | constructed |
| benchmark-control-06 | accepted | constructed | constructed | constructed |
| benchmark-control-07 | accepted | constructed | constructed | constructed |
| benchmark-control-08 | accepted | constructed | constructed | constructed |
| benchmark-control-09 | CONSTRUCTION_UNAVAILABLE | constructed | constructed | constructed |
| benchmark-control-10 | CONSTRUCTION_UNAVAILABLE | constructed (warnings) | constructed (warnings) | backend_error |
| benchmark-control-11 | UNSUPPORTED_DIALECT | constructed | constructed | backend_error |
| benchmark-control-12 | accepted | constructed | constructed | constructed |
| benchmark-control-13 | accepted | constructed | constructed | constructed |
| benchmark-control-14 | accepted | constructed | constructed | constructed |
| benchmark-control-15 | accepted | constructed | constructed | constructed |
| benchmark-control-16 | accepted | constructed | constructed | backend_error |
| benchmark-control-17 | UNSUPPORTED_DIALECT | constructed | constructed | constructed |
| benchmark-control-18 | accepted | constructed | constructed | constructed |
| benchmark-control-19 | accepted | constructed | constructed | constructed |
| benchmark-control-20 | accepted | constructed | constructed | constructed |
