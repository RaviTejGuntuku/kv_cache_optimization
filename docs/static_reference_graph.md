# Static reference graph: implemented foundation

**Checkpoint note:** The foundation described here has since been connected to
[bounded recursive generation](bounded_recursive_generation.md). Statements below
about pending recursive lowering describe this earlier checkpoint.

The compiler now analyzes a finite graph before expanding nonrecursive references.
Nodes identify canonical document locations and retain their source schema. A
pointer and an anchor pointing at the same location share a target node. Only
reachable schema locations are followed; unused definitions and instance-valued
annotations do not create evaluation edges.

```mermaid
flowchart LR
    Load[Load and check dialect] --> Graph[Resolve shared schema graph]
    Graph --> SCC[Identify recursive components]
    SCC --> Acyclic[Existing nonrecursive lowering]
    SCC --> Cyclic[Explicit unsupported diagnostic]
    Cyclic -. next implementation .-> Cert[Bounded feasibility certificates]
    Cert -.-> Procedures[Shared procedures and native calls]
```

Edges have two OCaml variants: `Same_instance` and `Child_instance`. Reference
edges and applicators such as `allOf`/`if` evaluate the same value. Object-field
and array-item edges move to a child value. Strongly connected components identify
recursive groups. A second analysis omits child edges to detect cycles that can
revisit the same value without structural progress.

| Schema | Graph result | Finite completion |
|---|---|---|
| `{"$ref":"#"}` | Same-instance cycle | Not established; normalization required |
| `{"type":"object","properties":{"next":{"$ref":"#"}}}` | Child-instance cycle | `{}` is a witness, but bounded recursive lowering is not implemented |
| Same schema with `"required":["next"]` | Same child-instance cycle | No finite JSON object can satisfy it; graph structure alone does not prove this |
| Original development D17, recursive package arrays | Child-instance cycle | Finite examples exist; generation remains unsupported pending certificates |

**This checkpoint does not enable recursive generation.** It prevents conflating
structural progress with productivity and gives later passes shared procedure
boundaries. Both cycle kinds currently return `CONSTRUCTION_UNAVAILABLE`, never a
false claim of unsatisfiability. Existing nonrecursive expansion remains; the graph
alone does not eliminate all repeated work in downstream passes.

Graph storage is O(V+E). Tarjan component analysis is O(V+E), excluding deterministic
diagnostic sorting. Reference target lookup also costs pointer traversal. Tests
include a 30-level branching reference graph with 91 nodes, mutual recursion,
anchor/pointer aliases, legacy sibling semantics, mixed progress/non-progress
cycles, and opaque payloads. No runtime code or artifact format changes.

Next: lower recursive components into reusable procedures; compute complete
bounded feasibility/cost tables; then have native calls consume structural and
output budgets. Optional children and empty arrays may provide exits, but required
children, minimum lengths, and intersecting assertions must be included in that
proof. Retain all feasible model alternatives rather than choosing one exit.
