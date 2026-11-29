# Regular matching checkpoint

Compiler/runtime artifact version: **value-plan-v30**. Regular string `contains` uses AOT DFA intersection/difference and the existing runtime matching-count planner. No GPU run; frozen benchmark manifests unchanged.

- `regression.log`: all 388 compiler/runtime tests pass (217.421s).
- `regression-before-field-instruction-fix.log`: initial full run caught a record-field prompt instruction regression; the field-specific instruction was restored, not the expectation removed.
- `handoff-regression.log`: 31 record-matching/prompt/workbench tests pass (22.641s).
- `sanitized.log`: five regular matching tests pass with the sanitized runtime (64.030s).
- `workbench.log`: dedicated persistent-session handoff integration test passes.
- `primary-preflight.json` / `supplemental-preflight.json`: all 30 expected dispositions and 91 native fixture probes pass on v30.
- `http-smoke.json` / `http-record-smoke.json`: manual-answer HTTP sessions through the local workbench produce the expected string array and record array. No learned model was used in these checks. The record smoke runs after restoring the field instruction.
- `policy-audit.json`: unchanged 26 authored probes, now 22 compiling / 4 unavailable, with source parent and compiler/runtime hashes. Not benchmark coverage or whole-feature certification.
- OCaml `dune runtest` passed.

The local manual workbench was refreshed at http://127.0.0.1:8773. Source changes include typed predicate metadata and deterministic prompts, with a documented follow-up to carry the chosen predicate explicitly into subsequent value questions. Enforcement already uses the selected DFA partition.
