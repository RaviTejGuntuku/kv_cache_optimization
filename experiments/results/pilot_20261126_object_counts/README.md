# Closed-record property-count checkpoint

Compiler/runtime artifact version: **value-plan-v29**. Adds a typed counted-record constructor with O(n²) AOT completion costs and constant-count table lookups per presence decision. The loader independently validates the table. No GPU run or benchmark-manifest modification.

- `regression.log`: all 382 compiler/runtime tests pass (202.450s).
- `sanitized.log`: all five counted-record tests pass with the sanitized runtime (26.321s).
- `policy-audit.json`: unchanged 26 authored probes, 21 compiling / 5 unavailable; source parent, change description and compiler/runtime SHA-256 recorded. Not benchmark coverage or whole-feature certification.
- `primary-preflight.json` / `supplemental-preflight.json`: v29 CPU preflight passes for all frozen 24+6 task dispositions and 91 instance probes (25 generation tasks, 5 expected errors).
- OCaml `dune runtest` passed.

Tests enumerate complete small finite languages across count bounds, required fields and byte budgets. Additional probes cover nonfinite string payloads, key filtering, empty records, non-object alternatives, malformed completion tables and a 30-field quadratic plan. Open/dependent/conditional counted records remain explicitly unsupported. Matching Linux compiler/runtime v29 binaries are required for the next GPU run.
