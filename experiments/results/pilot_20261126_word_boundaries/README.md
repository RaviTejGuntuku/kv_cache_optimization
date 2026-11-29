# Word boundaries: CPU correctness checkpoint

Compiler checkpoint parent: `d10eb247` (independent-oracle correction), following numeric partitions in `1831df72`. The compiler adds typed boundary assertions and eliminates them before JSON wire-DFA generation. Runtime source and artifact protocol remain unchanged (v30).

| Check | Observed result |
|---|---|
| OCaml build and unit tests | Passed |
| Focused boundary tests | 5 passed, 51.591 seconds |
| Full Python regression | 411 passed, 288.487 seconds |
| Sanitized boundary runtime/mask tests | 5 passed, 73.393 seconds |
| Frozen primary preflight | 24 tasks, 77 probes passed |
| Supplemental preflight | 6 tasks, 14 probes passed |
| Unchanged authored policy audit | 25 compile, 1 explicit construction gap |
| Workbench HTTP smoke | Two valid answers completed; two invalid answers rejected |

Tests cover scalar-neighbor boundary semantics, groups/alternation/repetition, Unicode, length limits, empty languages, runtime rejection, key filters, matching arrays, and exhaustive feasible token continuations for a small vocabulary. The full suite includes three independent-oracle tests. Compiler hashes agree across the audit and both preflight reports.

The initial raw Node oracle disagreed for unanchored `\B` on `a😀a`, reporting a zero-width match inside its surrogate pair. `oracle-discrepancy.json` preserves the observation. The separate oracle correction uses sticky Unicode matching at code-point positions, following ECMAScript search semantics; see [the rationale](../../../docs/ecmascript_validation_oracle.md). Production generation does not invoke that oracle. Historical results were not rewritten.

HTTP sessions were independent manual-answer tests, not retries. The workbench was refreshed at http://127.0.0.1:8773. The frozen task manifests and provenance are unchanged. Preflight is CPU candidate reachability/expected-rejection evidence, not model generation or a GPU comparison.

The remaining authored audit gap is nonfinite uniqueness combined with matching. The broader compiler contract includes other combinations not tested by these 26 examples. New billed GPU session approval remains pending; this checkpoint establishes neither baseline superiority nor serving performance.
