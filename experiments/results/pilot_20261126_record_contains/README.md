# Required-field matching, artifact v28

CPU evidence only. No learned-generation, GPU or whole-D12 acceptance claim.

- `verified-full-regression.log`: authoritative final compiler/runtime regression:
  all 360 tests pass in 186.252 seconds.
  `full-regression.log` retains the preceding 360-test passing run; a final guard
  and an additional invalid-answer assertion were added before the verified run.
- `focused-regression.log`: all five record tests pass in 20.619 seconds.
- `final-native-check.log`: final invalid-partition response test passes under
  sanitizers after the last guard change.
- `build-identity.json`: exact compiler/runtime binary and source hashes.
- `sanitizer-regression.log`: three native prompt/handoff, required-undeclared-field,
  and corrupt-cost tests pass against sanitized binaries in 2.589 seconds.
- `d12-subschema-probes.json`: exact extracted original core_fields schema, source
  pointer/hash and native probes. Two valid lists are reachable. Empty lists are
  rejected; a nonmatching-only list has no offered matching-count option (fixture
  harness reports MODEL_BACKEND_ERROR, not a generated invalid document).
- OCaml tests pass with `opam exec --switch=default -- dune runtest --root implementation`.

The record test enumerates arrays of length 0–2 over six records, at three byte
budgets. It also exercises absent partitions, required undeclared keys, open
properties, explicit unsupported guards, prompt field metadata and bad responses.
An initial test mistakenly used 28 bytes for a 30-byte minimum valid document;
that rejection was correct, and the test's feasible budget was corrected to 30.

The compiler/runtime both emit/require value-plan-v28. GPU preparation must build
matching binaries; previously recorded GPU results predate this constructor.
