# Shared procedure plans and native calls

**Checkpoint note:** The foundation described here has since been connected to
[bounded recursive generation](bounded_recursive_generation.md). Statements below
about pending recursive lowering describe this earlier checkpoint.

Artifact v27 adds `procedures`, a list of shared plan bodies, and a `call`
instruction containing a procedure index and checked `min_bytes`. Existing schema
compilation currently emits an empty table. Recursive-schema lowering remains
pending; this checkpoint implements its plan representation and runtime machinery.

The OCaml IR uses `Plan.Call of Plan.t`: the referenced body is a typed shared
value, not an unchecked string opcode or a second JSON schema. Its minimum cost is
inherited from the body. Serialization assigns indices in dependency order and
writes each physically shared body once. A body can call only an earlier body.
Metadata inspection memoizes shared nodes instead of following every path.

```mermaid
flowchart LR
    C[Future bounded recursion compiler] --> P[Shared typed procedure bodies]
    P --> E[Emit bodies in dependency order]
    E --> V[Native load: verify references and costs]
    V --> R[Execute reached calls with remaining budget]
    R --> H[Existing model hole requests]
```

The native loader recomputes each body's minimum cost, using already verified
callee costs. It rejects invalid indices, forward/self references, and forged
costs before exposing any model hole. Execution preserves the instance path,
committed context, and output budget across calls. Pure alias chains are followed
iteratively; the verified ordering proves termination of those chains. No runtime
SAT search, reference resolution, model retry, or new response protocol is added.

This DAG is intended for **depth-specialized recursive procedures**: one shared
body per schema procedure and relevant budget/depth state, not one body per path.
It does not yet establish which recursive states are feasible. That remains the
next compiler pass, together with explicit generation-limit plumbing. Native
procedure support alone must not be counted as recursive schema support.

Validation includes a 30-layer shared plan with exponentially many possible paths,
interactive/replay agreement, output-budget reservations, invalid-artifact tests,
and a 10,000-link alias chain. Existing nonrecursive schema behavior is covered by
the full regression. v26 artifacts must be recompiled for the v27 runtime.
