# Property-name generation checkpoint

Compiler change: exact key filtering for closed records and additional-field-only objects. Existing dictionary key DFAs and scoped duplicate exclusion are reused. Runtime, artifact version and benchmark manifests are unchanged. No GPU run.

- `policy-audit.json`: unchanged 26 authored probes; 20 compile / 6 remain unavailable. Contains source parent, change description and compiler SHA-256. Not benchmark coverage or whole-feature certification.
- `regression.log`: all 377 compiler/runtime regression tests pass (205.820s).
- `sanitized.log`: five property-name tests pass against the sanitized native runtime (13.294s).
- OCaml `dune runtest` passed.

Tests compare native reachability with an independent validator, using the existing ECMAScript regex adapter. They cover typed values, Unicode keys, length limits, finite-key permutations, byte budgets, excluded names, empty key domains, forbidden required keys, non-object applicability and explicit errors for unimplemented combinations. The old unknown-annotation rejection test now uses a genuinely unsupported mixed named/open key combination.
