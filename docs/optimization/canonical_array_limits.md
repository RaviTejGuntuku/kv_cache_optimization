# Canonical nested-array execution limits

Read-only audit2026-11-29 after canonical-array commit06ff548fd. No implementation
change or GPU run. This corrects the preliminary concern that production nested
arrays necessarily bypass max_items: **the strict preparation path already binds
the default count before canonicalization**.

## Current contract in code

`PreparedSchema.prepare` calls `prepare_strict_source` with its normalized policy.
That function passes max_items, max_value_bytes and other generation defaults to
the OCaml compiler, using compilation mode `schema`. In `lower.ml` the ordinary
array constructor chooses:

```
effective_max = schema.maxItems                         if present
                max(schema.minItems, schema.minContains,
                    policy.max_items)                  otherwise
```

The minContains term applies when a contains predicate exists. The original schema
is not rewritten. A typed Plan.Array receives these counts; Canonical_plan then
embeds them as exact bounded repetition when it collapses a record into a DFA.
Therefore a later certificate traversal need not rediscover the nested array: its
count bound is already present in the wire language. Tuple lowering follows the
same default-count convention before its prefix/tail plan is canonicalized.

`compile.ml` records `completion_lowering_limits`. `certify_artifact` rejects a
provided lowering-limit value that differs from the requested policy, requiring
recompilation rather than silently widening/reusing an incompatible DFA.
`PreparedSchema` also persists the policy with the reusable artifact.

## CPU evidence: exact nested DFA membership

Schema under test: one-item unique array whose item is a closed record with required
field a, an ordinary array of booleans. Compile in `schema` mode with explicit
lowering limits, then directly run JSON wires through the emitted canonical-item DFA.
No runtime/model selection is involved in this membership check.

| Nested source assertion | max_items default | Accepted nested lengths tested0..6 |
|---|---:|---|
| no min/max | 2 | 0,1,2 |
| no min/max | 3 | 0,1,2,3 |
| maxItems5 | 2 | 0,1,2,3,4,5 |
| minItems3, no max | 2 | 3 |

In all four cases the artifact records the supplied max_items value in
completion_lowering_limits. This proves the strict compiler path can distinguish
policy2from policy3 INSIDE the canonical record language. It also proves that
max_items is not currently a hard global cap: schema bounds can override it.

The six canonical-array regression tests use the direct byte-budget compiler path,
which omits these defaults. Their cyclic unbounded-array DFA is intentional for
that mode and does not show a strict-preparation bug. The code/test warning is
about later traversal of an already-collapsed DFA, not the full production path.

## Actual ambiguity and residual compatibility hole

1. `DEFAULT_POLICY.max_items` is a completion DEFAULT for otherwise unbounded
   arrays, not a hard per-array ceiling. Certificate `bounded_count` likewise uses
   max(schema minimum, default) when no maximum exists and preserves explicit maxima.
   Existing design text in docs/json_generation_design.md section25 says schema
   minItems3with request limit2 yields NO_INSTANCE_WITHIN_LIMITS. That is true for
   a separately specified HARD limit, but false for today's max_items default.
   Do not describe this field as an unconditional maximum without changing semantics.
2. The generic `certify_artifact` API permits an empty completion_lowering_limits
   object. A byte-budget-specialized artifact compiled at BACKEND_MAX_BYTES with
   no lowering defaults could contain a cyclic canonical nested-array language.
   Later certification cannot impose a nested count default because it only sees
   the DFA. Such imported artifacts need explicit provenance/compatibility handling.
   Normal `PreparedSchema.prepare` does not follow that path.
3. Whole-item byte allowance still independently bounds a canonical record and
   its internal arrays. The policy's max_value_bytes is also generally a default
   rather than an absolute global ceiling; schema minima and finite domains can
   enlarge preserved bounds. Do not infer a hard per-string or per-array cap from
   the field names alone.

## Recommended interface before production rollout

Keep the production order already present:

```
original schema + completion defaults
  -> normalized typed plan with effective per-node count bounds
  -> canonical DFA and capacity analysis
  -> tokenizer linking/certificate
  -> immutable reusable artifact
```

No tokenizer-linked DFA product is needed for the normal path. Such a product would
need to recover JSON nesting/count positions, cost extra automata work and rebuild
capacity/exclusion tables; it duplicates information available before canonicalization.
Do not mutate schema predicates to inject defaults before normalization.

For new canonical domains, make provenance explicit: add an array-bearing flag or
small count-policy certificate derived from the typed child plan before collapse.
Require matching compiler-bound count policy when certifying an array-bearing
canonical domain. Missing or mismatching provenance should request recompilation
of the original schema with the requested execution defaults, not declare the
schema unsupported/unsatisfiable. Retain legacy scalar canonical artifacts where
no hidden count constraint exists. The minimum implementation can bind the existing
artifact-level completion_lowering_limits to that new domain marker; it does not
need every nested array path or a second serialized representation.

If the intended request API also needs a HARD item cap, introduce an explicitly
separate limit and intersect it after schema normalization at typed-plan nodes,
before canonicalization. Check schema minima against that cap, preserve every
remaining alternative, and stamp it into artifact compatibility. Do not silently
reinterpret existing max_items configurations/history as hard caps. This is a
contract decision; no new knob or rejection was implemented in this audit.

## Required verification before declaring G2 complete

- Production T20 prepare/link/save/load at the actual numeric and execution profile.
- Nested array at effective default length accepted; next length rejected.
- Explicit schema maximum and minimum cases matching the table above.
- Loading under a different default requires recompilation; same-policy load
  preserves exact domain and capacity histogram.
- Imported unstamped array-bearing canonical artifacts fail preparation explicitly
  or are rebuilt AOT, rather than silently claiming the requested nested default.
- Model extraction of the original source, plus whole-value uniqueness cases;
  no unique-hive-tag shortcut and no retry-based duplicate repair.

Evidence locations: implementation/sequential_run.py prepare_strict_source;
implementation/compiler/lower.ml array constructor and distinct_array;
implementation/compiler/compile.ml completion_lowering_limits;
implementation/completion_certificate.py certify_artifact and bounded_count;
implementation/compiler/canonical_plan.ml Plan.Array/Plan.Tuple cases.

## Implemented provenance check

The typed canonical domain now carries contains_array, emitted on canonical_dfa
items before structure becomes opaque. certify_artifact refuses an array-bearing
domain without matching compiler-bound max_items metadata and requests original
schema recompilation. Scalar-only legacy domains remain valid. The new
test_canonical_array_policy covers default2embedded membership, missing/changed
policy rejection and scalar compatibility; combined certificate suite18tests pass.
Production linking/save/load verification remains separate.
