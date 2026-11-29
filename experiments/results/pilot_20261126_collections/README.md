# Frozen collection comparison — November 26

Raw results and the remote log were synced before independent validation.
`analysis.json` covers all 25 task/system pairs. Three original tasks (T05/T08/T09)
and two explicitly authored prompts (N01/N02) use unchanged original schemas.
Frozen source: `ba38f4d1`, artifact v17. Same Qwen3-8B revision, greedy decoding,
reasoning off, 2,048 model tokens, prefix prompts, no retries; this is a serial
correctness adapter, not production serving throughput.

| System | Valid completions / 5 | Invalid completed output | No document |
|---|---:|---:|---:|
| Ours, source-grounded | 4 | 0 | 1 |
| Plain | 5 | 0 | 0 |
| XGrammar fixed | 5 | 0 | 0 |
| XGrammar arbitrary key order | 5 | 0 | 0 |
| Strict llguidance | 0 | 0 | 5 |

Our T08 run reported `EVIDENCE_MISSING` at `/lab_analysis/xrf_strontium_ppm`.
It is a failed completion, not an emitted schema violation. Strict llguidance
rejects the uniqueness schemas. This run does not show a completion advantage
over plain or XGrammar. T05 omitted optional telemetry tags and therefore does
not exercise numeric uniqueness. N01 did emit distinct `[101,102,103]`; N02 is
schema-valid but fails the exact-fact semantic rubric. Record-domain coverage is
also tested independently by exhaustive small-language CPU tests.

The later conformance-only T08 experiment changes the prompt and allowed failure
language. Keep it separate rather than replacing the failed source-grounded row.
