# Bounded static-reference generation

Implemented for recursive schemas that lower through the existing constructors,
including nested records/arrays, optional children, empty-array exits, mutual
recursion, and disjoint recursive choices. Original development schema D17 now
compiles and its nested package-record fixture is reachable.

## Generation limit and semantics

`max_recursive_calls` is a request limit, default **128**, recorded in the artifact.
It counts reference entries into a recursive graph component along one output
path. Acyclic aliases do not consume it. This is not JSON Schema semantics and is
not a claim that 128 is a theoretical threshold. The output-byte limit still
bounds total width and value size. The workbench exposes the setting; Python's
`compile_schema` accepts `generation_limits={"max_recursive_calls": n}`. The CLI
accepts that object after the numeric profile (use `null` for no numeric profile).

At allowance zero, an optional recursive child may be omitted and an array may
be empty if its original schema permits that. A required recursive child cannot
be replaced by null, omitted, or truncated. Exhaustion returns
`NO_INSTANCE_WITHIN_LIMITS`; it does not prove global unsatisfiability.

```json
{"type":"object","properties":{"next":{"$ref":"#"}},"additionalProperties":false}
```

With allowance one, `{}` and `{"next":{}}` are reachable. `{"next":{"next":{}}}`
exceeds the declared limit. Adding `"required":["next"]` leaves no finite bounded
completion and compilation fails before any model call.

## Compiler and runtime contract

```mermaid
flowchart LR
    G[Canonical reference graph] --> D[Typed AST with reference nodes]
    D --> C[Memoized target + remaining-call states]
    C --> P[Feasible shared procedure bodies and exact minimum costs]
    C --> F[Explicit infeasible or unsupported result]
    P --> R[Native budgeted calls and existing hole instructions]
```

AOT lowering memoizes `(canonical target, remaining allowance)`. Reference targets
outside recursive components are normalized as ordinary ASTs. Every recursive
entry decreases the allowance. Existing constructors combine child costs, enforce
required fields/item counts, and prune only states proved infeasible under the
limits. They retain every supported feasible semantic alternative. No list of
complete JSON witnesses is enumerated.

Procedure bodies share lower-depth callees, so a binary tree does not require a
plan for every root-to-leaf path. For P procedure targets and allowance D, there
are at most O(P(D+1)) memoized states; each state still incurs its local constructor
cost. This is not a polynomial bound on arbitrary schema compilation. Numeric and
regular-language construction, intersections, and normalization retain their own costs. The composition-policy pass memoizes
its small context state over the shared graph rather than expanding reference paths.

Runtime executes the certified bodies, reserves required suffix costs, and asks
only existing count/presence/value/choice questions. There is no runtime schema
solver or retry. The native loader checks call ordering and cost metadata. This
is tested construction, not a formal verification claim.

## Current boundaries

Same-instance reference cycles remain unsupported. Applicator composition rules
still apply across references. General intersections on a recursive call,
reference-based finite-candidate validation, and recursive matching predicates
remain explicit unsupported combinations when the existing constructors cannot
establish them. This implementation does not make arbitrary recursive schemas
supported merely because they have a syntactic exit.

Tests cover every small bounded binary tree, mutual recursion, nullable and
oneOf exits, a 100-level chain, exact byte boundaries, required cycles, invalid
nested records, acyclic value aliases, and the original D17 schema. The D17 GPU
request is an authored installation-report extraction task on the unchanged
benchmark schema, separate from original benchmark task claims.
