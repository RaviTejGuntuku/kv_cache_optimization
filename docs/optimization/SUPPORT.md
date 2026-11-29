# Support boundary: independently constructible decision trees

User correction, 2026-11-29: **reject M-eval-287 and T20**. This supersedes
all earlier instructions in these documents to accept all eight original rejections.
Historical compilation results remain evidence, not authorization to expand support.

## Algorithmic acceptance rule

Accept decision trees with independently constructible branches. The compiler must
establish all four conditions:

1. Guards have exact, computable partitions (for example, gold versus other metals,
   or precision versus other strings). Nesting is allowed.
2. A branch cannot change or invalidate a controller already chosen. It may impose
   constraints on later fields.
3. Remaining fields are independently constructible, or use another supported
   decision tree. Reject unresolved cross-field interactions, including rules that
   couple a local presence choice back to its controller or another presence group.
4. Support isolated **at-least-one-field** presence groups. Each member retains its
   independently supported value constraints. Reject overlapping groups, exclusions,
   or object-wide property counts that couple a group to other choices.

These are schema-shape restrictions, not time, memory, state-count, or plan-size
cutoffs. Do not select one witness or discard feasible semantic alternatives.

## Original regression cohort

| Case | Intended result | Mechanism / boundary |
|---|---|---|
| M-eval-293 | Accept | Supported nested guards; preserve controller absence semantics |
| M-eval-274 | Accept | Independently constructible nested branches |
| M-eval-283 | Accept | Independently constructible nested branches |
| M-eval-253 | Accept | Exact literal string versus complement partition |
| M-eval-272 | Accept | Isolated at-least-one presence group; preserve both-present option |
| M-eval-284 | Accept, verified against the rule above | Supported independent later-field requirements |
| M-eval-287 | Reject | Coupled controller/presence/exclusivity interaction outside the rule |
| T20 | Reject | Uniqueness over records containing arrays remains outside the supported subset |

Rejections must follow general structural checks, never task IDs. Include positive
and negative neighboring schemas. Ordinary arrays and supported scalar-record
uniqueness must not be rejected merely because T20 is outside scope.

For the six acceptance targets, verify original-schema compilation with production
numeric profile, tokenizer linking, disk roundtrip, runtime generation and independent
validation. Model extraction remains a separate semantic-quality measurement.
For the two rejection targets, verify explicit unsupported-feature diagnostics;
never count them as timeouts or successful generated documents.

Record schema hashes, accepted forms, compile/runtime work and independent small-domain
oracle checks. Keep unsatisfiable schema, unsupported shape, operational error and
execution-policy insufficiency distinct.
