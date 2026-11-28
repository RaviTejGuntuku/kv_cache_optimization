# Are benchmark conditionals small enough for AOT?

Measured 2026-11-24. **The inspected conditional structure makes AOT worth pursuing;
worst-case SAT complexity alone does not justify the strict initial exclusions.**
This measures source structure and selected guard-dispatch tables, not compiler
runtime or complete generation-plan size. The selected conservative policy has
not been silently replaced.

## 1. Problem size means more than the keyword count

For a finite Boolean encoding, SAT complexity concerns the total encoding size:
decision variables and constraint clauses. One `if` may contain an arbitrarily
large schema. Conversely, many `if`s may all test one enum value.

For `k` independent binary tests there are at most `2^k` truth patterns: six tests
give 64. These are guard outcomes, **not complete JSON instances**, and deciding
whether each pattern has a witness can still involve nontrivial branch schemas.
If tests concern the same required enum, use its values rather than treating the
tests as independent Booleans. For separate reusable subobjects, compile reusable
plans rather than unrolling every array instance or multiplying their alternatives.

## 2. Counts across the cached benchmark pools

All 5,223 original schema hashes match the earlier inventory. Counts include
explicit schema locations in definitions, including unused definitions. “Median”
and maxima below are among schemas containing explicit `if`.

| Pool | Total | With `if` | Median conditionals | Maximum | With `if` and at most 6 conditionals |
|---|---:|---:|---:|---:|---:|
| Benchson create/test | 150 | 1 | 1 | 1 | 1/1 |
| mdonigian | 500 | 101 | 1 | 3 | 101/101 |
| ExtractBench | 5 | 0 | — | 0 | — |
| JSONSchemaBench test | 2,855 | 16 | 4.5 | 31 | 9/16 |
| SchemaBench Complex cached subset | 888 | 29 | 2 | 23 | 25/29 |
| SchemaBench Escape local model schemas | 825 | 29 | 2 | 81 | 25/29 |

**161/176 conditional-bearing schemas (91.5%) have at most six explicit conditionals.**
mdonigian's distribution is 74 schemas with one, 25 with two, and two with three.
This is stronger evidence for a practical pilot than hypothetical large SAT encodings.

## 3. Do those conditions interact?

We also built an approximate overlap graph: each conditional is a node, connected
when guards/consequences touch overlapping named field paths. Parent/child path
overlap and wildcard constraints are included. Shared read-only controllers also
connect nodes; this intentionally includes easy switches, not just hard interactions.

| Pool | Conditional-bearing schemas whose largest observed overlap group has at most 3 conditions | At most 6 | Largest observed group |
|---|---:|---:|---:|
| Benchson | 1/1 | 1/1 | 1 |
| mdonigian | 101/101 | 101/101 | 3 |
| JSONSchemaBench | 7/16 | 12/16 | 25 |
| Complex subset | 21/29 | 25/29 | 23 |
| Escape local | 25/29 | 26/29 | 76 |

165/176 have observed groups of size at most six. **These are not proven independent
components:** references are not expanded, external base constraints can connect
groups, and exclusive branches can inflate overlaps. The graph is a triage tool,
not a sound decomposition algorithm or a final plan-size estimate.

## 4. Separating examples from the corpus

### Small nested chain: mdonigian `eval-295`

The required `cook_type` enum is `brisket`, `ribs`, `pulled_pork`, `chicken`.
Its three nested conditionals implement:

```text
brisket     -> require point_to_flat_ratio
ribs        -> require rack_count
pulled_pork -> require pull_fiber_count
chicken     -> no extra required field from this chain
```

This suggests a **four-way dispatch**, not a difficult Boolean search. Branches
refer back to existing numeric field definitions, which remain a separate scope issue.

Valid complete instance, checked against the original schema:

```json
{
  "pit_id_code": "PIT-1234",
  "cook_type": "ribs",
  "smoke_penetration_index": 5,
  "bark_crispness_rating": 4,
  "rack_count": 2
}
```

Removing `rack_count` makes it invalid. Four complete valid instances (one per
enum value) and three missing-consequence negative instances were validated.
The earlier conservative syntax screen rejects this chain; that is not evidence
of computational difficulty.

### Large count, small dispatch: Complex Cybus connection schema

`cybusio_vscode-ext-utilities_connectionSchema.json` has 23 conditional rules.
All test distinct values of one required 23-value `protocol` enum, for example
`Http`, `Mqtt`, and `Opcua`, then constrain the `connection` object.

Evaluating the original guards on every declared enum value produced exactly
23 different activation patterns, with one guard active per value. The switch
does not have `2^23` feasible guard combinations. Branch bodies include references;
this experiment does not establish their feasibility or complete plan size.

### Largest count: Escape row 503, Oh My Posh

There are 81 explicit `if`s across this schema. Of those, 76 test a segment's
required `type`; its declared enum has 71 values. Evaluating those guards produced
71 activation patterns: 70 activate one guard, and `iterm` activates none of these
76 guards. Two more segment rules
test `style`; three rules occur in the block definition.

Thus `2^81` is a misleading estimate. Type dispatch is small, and style/block
logic must be analyzed separately. Optional configuration fields, references,
array repetition and full branch constraints are not counted as solved.

### A case needing more than enum dispatch

Complex `simonjupp_elixir-ajv-keywords_faang-schema.json` has 14 explicit conditions.
Some inspect all items of `attributes.material`, others operate inside each item,
and consequences constrain biological attributes and ontology terms using `contains`.
The shared controller tests alone do not describe this workload: array-wide guards
can interact with item-level generation. This is an appropriate harder pilot case.

JSONSchemaBench's `minecraft-item-modifier` has 31 conditions, including 23 tests
of `function`. That field is optional in the local item schema: when absent,
`properties`-only guards can all pass. A compiler must include absence and resolve
references/recursion; it must not assume every tag schema is an exclusive switch.

## 5. Engineering conclusion

The measured data supports an AOT prototype with shared constraint representations
and cheap per-request traversal. Start with real tag switches, small interacting
finite choices, and nested chains; they recover useful cases that the strict syntax
policy rejects. This does not yet select unrestricted support or reverse the source
applicator-composition restriction. Several examples use `allOf` wrappers, so a
scope revision would be needed to accept them under the earlier policy.

Measure compilation and artifact bytes before choosing a hard cutoff. Do not impose
a “six conditionals” limit: it would reject the cheap 23-way dispatch while allowing
one very complicated guard. A suitable pilot reports guard classes, independent
decision fields, feasible transitions, shared graph nodes, branch-body constraints,
compile time and runtime work. Failure to finish is not unsatisfiability, and a
partial graph is not a complete supported plan.

The remaining uncertainty is **the cost of compiling branch contents and their
interactions**, not evidence of large independent Boolean condition sets in most
of this corpus. No timing or memory claim about the future compiler is made.

## 6. Reproducibility and limits

- [Analysis script](../benchmarking/grammar_headroom/audit_conditional_scale.py).
- [All per-schema measurements](conditional_scale_audit.json): hashes, paths,
  guard/effect footprints, overlap edges and shared-controller groups.
- [Checked examples and dispatch tables](conditional_scale_examples.json).
- Inputs and selection limits are unchanged from the
  [conditional coverage screen](conservative_conditionals_coverage.md).

Reproduce counts with:

```sh
.venv-structured-gen/bin/python -m benchmarking.grammar_headroom.audit_conditional_scale
```

The scope is all cached pools, not every published benchmark artifact: Complex
omits 48 larger listed files; Escape is the local `model_schema` split; Custom is
not inspected. Referenced schemas are not expanded; definitions are counted once
as syntax, not once per runtime instance. Conditional behavior encoded solely with
dependencies, `not`, or other applicators is not included in the `if` counts.
Nothing here establishes full Draft 2020-12 coverage or generation guarantees.
