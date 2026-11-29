# Adjacent-hole prefix reuse opportunity

Potential adjacent-hole prompt-prefix reuse only. No context deleted. No KV engine support, GPU latency, cache residency, or numerical-equivalence claim.

Within each task, retain only the immediately preceding hole input-token sequence. Reset between tasks; first hole gets no reuse. Longest common token prefix is capped at current input length minus one. Previous generated answer tokens are not included.

The full renderer preserves its entire original prompt. The local renderer is the separately labeled context-reduction ablation; this report does not attribute its prompt changes to prefix caching. Both are evaluated on frozen original-run decision packets, not new model trajectories.

| Task | Full input | Full reusable prefix | Full reuse | Local input | Local reusable prefix | Local reuse |
|---|---:|---:|---:|---:|---:|---:|
| D13 | 10,072 | 2,883 | 28.6% | 8,133 | 1,103 | 13.6% |
| benchmark-control-04 | 2,844 | 1,391 | 48.9% | 2,681 | 605 | 22.6% |
| benchmark-stress-35 | 15,462 | 7,968 | 51.5% | 11,630 | 1,038 | 8.9% |
| benchmark-control-13 | 3,322 | 1,588 | 47.8% | 2,351 | 820 | 34.9% |
| benchmark-stress-12 | 414,472 | 315,441 | 76.1% | 274,071 | 6,377 | 2.3% |
| benchmark-control-03 | 1,131 | 407 | 36.0% | 966 | 302 | 31.3% |
| benchmark-control-09 | 34,207 | 13,115 | 38.3% | 21,405 | 4,115 | 19.2% |
| benchmark-stress-26 | 11,843 | 8,237 | 69.6% | 6,650 | 1,131 | 17.0% |
| T02 | 3,025 | 1,514 | 50.0% | 2,597 | 1,178 | 45.4% |
| T05 | 6,150 | 3,954 | 64.3% | 4,646 | 2,715 | 58.4% |
| T06 | 3,423 | 2,003 | 58.5% | 2,940 | 1,647 | 56.0% |
| T08 | 24,698 | 18,911 | 76.6% | 17,198 | 12,307 | 71.6% |
| T10 | 29,541 | 20,738 | 70.2% | 23,142 | 15,248 | 65.9% |
| T11 | 27,299 | 19,141 | 70.1% | 21,753 | 14,534 | 66.8% |
| T18 | 37,049 | 28,274 | 76.3% | 26,951 | 19,496 | 72.3% |
| **Total** | **624,538** | **445,565** | **71.3%** | **427,114** | **82,616** | **19.3%** |

Potential remaining input tokens: full 178,973; local 344,498. These counts are not latency predictions: attention still reads cached prefixes, cache handling has overhead, and compiled/schema work is unchanged.

Actual reuse would require a backend that safely retains/truncates request-local model state for an identical token prefix, with compatible model parameters, positions and attention configuration. This analysis implements none of that and does not assume that the current decoder supports it. It evaluates a single previous input prefix, not an unlimited cache of all earlier requests.
