# Local conformance prompt ablation: token counts

CPU token counts only. Reuses old decision packets/choices; no new model outputs, semantic-quality measurements, validity measurements, or latency measurements.

The optional `render_conformance_local` retains original task/source verbatim, all committed semantic values and decisions, local constraints, options, domain restrictions, generation limits, and description/title context. It omits the full document schema and verified internal selected-schema blobs. Existing full-context rendering is unchanged. Removing global schema context may change semantic choices; no equivalence or quality claim is made.

| Task | Holes | Full input tokens | Local input tokens | Reduction |
|---|---:|---:|---:|---:|
| D13 | 11 | 10,072 | 8,133 | 19.3% |
| benchmark-control-04 | 7 | 2,844 | 2,681 | 5.7% |
| benchmark-stress-35 | 11 | 15,462 | 11,630 | 24.8% |
| benchmark-control-13 | 9 | 3,322 | 2,351 | 29.2% |
| benchmark-stress-12 | 57 | 414,472 | 274,071 | 33.9% |
| benchmark-control-03 | 4 | 1,131 | 966 | 14.6% |
| benchmark-control-09 | 41 | 34,207 | 21,405 | 37.4% |
| benchmark-stress-26 | 12 | 11,843 | 6,650 | 43.8% |
| T02 | 7 | 3,025 | 2,597 | 14.1% |
| T05 | 8 | 6,150 | 4,646 | 24.5% |
| T06 | 5 | 3,423 | 2,940 | 14.1% |
| T08 | 14 | 24,698 | 17,198 | 30.4% |
| T10 | 19 | 29,541 | 23,142 | 21.7% |
| T11 | 18 | 27,299 | 21,753 | 20.3% |
| T18 | 22 | 37,049 | 26,951 | 27.3% |

Total: 624,538 → 427,114 input tokens across the same frozen holes.

Counts include the same Qwen chat template used by the measured run. These are cumulative input tokens, not unique context tokens or output budgets. A fresh GPU run is needed to measure latency, validity, and semantic behavior. Local constraints can themselves contain rich subschemas; these remain in the prompt.
