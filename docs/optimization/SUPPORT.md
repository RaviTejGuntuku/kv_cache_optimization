# Expand support for all eight original rejections

Target original IDs below from experiments/specs/targeted_semantic60/tasks.json.
This supersedes the former deferral of T20, M-eval-284 and M-eval-287. Acceptance
must arise from a general schema rule, not an ID-specific exception or dropped
constraint. No arbitrary compile-time, state-count or artifact-size rejection.

| Original case | Required mechanism / investigation | Current evidence |
|---|---|---|
| M-eval-293 | Nested guards on one finite controller; preserve common constraints and absent-controller semantics | caec2faea CPU tests pass on small explicit numeric profile; production prep failed, unresolved |
| M-eval-274 | Same-controller nested branches | Small-profile CPU evidence only |
| M-eval-283 | Same-controller nested branches | Small-profile CPU evidence only |
| M-eval-253 | Literal string versus complement language; retain arbitrary allowed nonliteral values | Not implemented |
| M-eval-272 | Isolated at-least-one presence group: karat_mark, hallmark_image_id or both when gold | Not implemented; preserve both-present alternative |
| T20 | Exact uniqueness for records containing arrays | Investigate canonical structural equality plus completion/capacity constructor; hash set alone is insufficient |
| M-eval-284 | Exact interaction of root conditional and alternative constraints | Audit full schema; derive specialized general constructor or present precise obstruction |
| M-eval-287 | oneOf overlap/exclusivity including missing discriminators | Enforce exactly one branch; cannot silently treat as anyOf or just require a convenient discriminator |

For each: record schema hash, formal accepted shape, compile-time algorithm and
complexity, runtime work, preservation of feasible semantic alternatives, and
negative boundary examples. Distinguish invalid/unsatisfiable schemas, unsupported
combinations, operational failure and execution-policy insufficiency.

Validation sequence: compile ORIGINAL schema with production configuration;
prepare/link; save/load artifact; generate under adversarial/scripted CPU fixtures;
validate independently; exercise source extraction in model pilot. A reduced numeric
profile or hand-simplified schema is a diagnostic, not fulfillment of original-case
support. Cover all conditional arms and absence cases, not only reference answers.
Use exhaustive small-domain oracle comparisons where meaningful.

If broad unrestricted support is impractical, implement an exact structural subset
that includes these cases and explain its boundary. Do not choose one witness,
force semantically unwarranted fields, or omit valid values to manufacture acceptance.
If an exact constructor cannot be established, bring the evidence to the user;
all-eight completion remains unmet until resolved or explicitly changed by them.
