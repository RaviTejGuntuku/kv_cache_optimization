# Numeric contains: CPU correctness checkpoint

Parent commit: `950f155c`. Changes add exact numeric matching partitions and preserve those restrictions when canonicalizing value domains. Artifact format remains v30; runtime source is unchanged. Tested binary hashes are recorded in the audit and preflight artifacts.

| Check | Result |
|---|---|
| Full Python regression | 403 tests passed, 234.331 seconds |
| Sanitized numeric matching/exclusion tests | 12 tests passed, 15.949 seconds |
| OCaml build and unit tests | Passed |
| Frozen primary preflight | 24 tasks, 77 probes passed |
| Supplemental preflight | 6 tasks, 14 probes passed |
| Authored policy audit | 24 compile, 2 explicit construction gaps |
| Workbench HTTP smoke | `[2,0]` completed; wrong-partition value rejected |

The preflight checks expected compilation/rejection outcomes and candidate reachability through the real runtime. It is not model generation. The HTTP cases are independent manual-answer sessions, not retries. Supplemental provenance remains five unchanged full schemas with authored requests plus one explicitly extracted subschema; no benchmark task or schema was changed for this checkpoint.

New tests compare entire small numeric wire languages against an independent exact-decimal validator, checking that matching and nonmatching partitions are disjoint and cover the base language. They also test finite numeric predicates, type predicates, counts/order, profile exhaustion, invalid responses, and required numeric record fields.

Remaining audit gaps are regular word boundaries and nonfinite uniqueness combined with matching. Passing this small audit would not establish the whole compiler contract. No GPU comparison, model success rate, serving-performance improvement, or superiority over a baseline is claimed here. New billed GPU session approval remains pending.
