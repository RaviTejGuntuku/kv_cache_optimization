# Regex character-set checkpoint

Compiler changes: typed finite/cofinite character-set algebra, complement escapes, and UTF-8 scalar literal decoding. Runtime and artifact version are unchanged. No GPU run or benchmark-manifest modification.

- `policy-audit.json`: unchanged 26 authored policy probes, now 19 compiling / 7 unavailable. Source parent, change description and compiler SHA-256 recorded. This is not benchmark coverage or whole-feature certification.
- `regression.log`: all 372 compiler/runtime regression tests pass (194.417s).
- `sanitized.log`: all 16 regex tests pass with the sanitized native runtime (12.076s).
- OCaml `dune runtest` passed.

The regex tests include JavaScript Unicode-mode oracle comparisons, set unions and complements, ASCII digit/word semantics, Unicode whitespace, Unicode literals/ranges, supplementary characters and scalar endpoints, native byte-budget rejection, malformed UTF-8 output rejection, invalid range endpoints, and explicit rejection of unimplemented boundary/property escapes.
