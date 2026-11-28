# Deterministic allOf intersections

The typed normalization pass can now merge ordinary constraints before plan
generation. It intersects types, exact numeric intervals/multiples, string
lengths and an identical or single regex, object fields, homogeneous/positional
items, item-count bounds, uniqueness flags, and a single compatible matching
predicate. It does not join independent choice systems or run SAT.

| Schema shape | Exact result |
|---|---|
| `allOf: [{type: number, multipleOf: 0.2}, {multipleOf: 0.3}]` | Multiples of 0.6, within the explicit numeric profile |
| `allOf: [{type: array, items: {enum: [0,1]}}, {minItems: 2}, {maxItems: 3}]` | Every binary array of length 2 or 3 |
| Two closed object conjuncts declaring only `a` and only `b`, neither required | Only `{}`; neither key is allowed by both scopes |
| The preceding object schema with `a` required | Unsatisfiable, rather than an object created by blindly unioning declared keys |
| One array conjunct has `contains`; another has only `minContains`/`maxContains` | The orphan matching bounds remain ignored |

For each declared object key, the pass intersects the value rule that applies
in **each original object scope**: its named property rule, or that scope's
additional-property rule. Other keys use the intersection of additional rules.
Requiring a key does not declare it. This also supports exact finite filtering
when one of the intersected property rules has an explicit `enum` or `const`.

Tuple merging follows the same principle by position: before a conjunct's prefix
ends, use its positional rule; afterward, use its own `items` rule. The resulting
prefix covers both original prefixes, and the tail intersects both tail rules.
Array lengths remain separate assertions; a prefix does not force an item to
exist. The existing generator reserves completion bytes for remaining items.

Numeric `multipleOf` intersections use a rational-decimal least common multiple.
The algorithm factors coefficient powers of 2 and 5 and combines arbitrary-size
decimal exponents symbolically. It never materializes an enormous power of ten.
The arithmetic tests cover 128,064 divisibility comparisons plus huge positive
and negative exponents. Bounds retain exclusive/inclusive endpoint semantics.

Every rewrite preserves the original instance language. Type-inapplicable
assertions are removed only after the resulting type is known. Empty type
intersections become false schemas; insufficient representation/output limits
remain distinct from schema unsatisfiability.

Remaining boundaries are explicit: different regex intersections, different
matching predicates, pattern-key interactions, dependency/conditional joins and
other unsupported combinations retain an unreduced conjunction and fail with an
appropriate diagnostic. The selected broader policy still has implementation
gaps; this is not general `allOf` support. The original artifact retains the
source schema, and model-facing descriptions preserve conjunction semantics.

The work is AOT, polynomial in explicit schema/candidate sizes for these local
rewrites, plus the existing numeric/DFA construction costs. Runtime uses the
existing plans and masks, with no new solver, retries or repair. Five focused
tests compare candidate languages with an independent validator (exact rational
divisibility and ECMAScript regex semantics), including closed-key scopes,
positional tails, type intersections, bounds, and unsupported combinations.

The full Python suite passes **278 tests** (80.683 seconds), plus OCaml tests.
The focused intersection tests also pass after adding the explicit two-closed-
objects regression. This change is later than the frozen v25 GPU snapshot.

Conjunction-only nesting, including through static reference aliases, now reaches
the exact normalization pass. This implements the accepted safe-`allOf`
normalization rule; it does not permit mixed choice composition. The resolver
tracks an explicit applicator context and still rejects choice/conditional/
negation interactions in the same instance scope. Twenty-three focused
intersection/reference/applicator tests pass.

After conjunction-only reference/nesting support, all **279 Python regressions**
pass (81.127 seconds), plus OCaml unit tests.

An unreduced nested pure conjunction is reported as `CONSTRUCTION_UNAVAILABLE`,
not mislabeled as prohibited choice composition. Thirteen focused tests pass
after this diagnostic refinement.

When source-schema projection cannot locate a field through `allOf` or a static
reference and yields `true`, the model prompt now uses the compiled hole's
enforced local constraints. A handoff regression checks merged string bounds;
27 intersection/prompt/live-driver/numeric-profile tests pass. Native enforcement
was already correct; this fixes the prompt's description of the value domain.

The final local suite, including prompt-domain fallback, passes **280 tests**
(80.998 seconds). Raw logs are in `experiments/results/pilot_20261126_intersections/`.

## One choice with common assertions

The normalizer now handles one `anyOf` or `oneOf` under a deterministic `allOf`.
It intersects the common assertions with **every** branch. It preserves `oneOf`
exclusivity; it does not replace it with `anyOf`, pick a witness, or construct a
product of several choices. The resolver shares a one-choice allowance through
nested conjunctions and resolved static references. Independent property/item
scopes get their own allowance. Multiple interacting choice systems still fail
with `UNSUPPORTED_COMBINATION`.

For example, `allOf: [oneOf: [stopped, waiting, running, error], commonFields]`
becomes four branches, each retaining its original state constraints and the
common fields. This implements the policy's existing permission for linear
branch filtering. Compile-time work copies/intersects the common constraints
once per branch (plus each underlying constructor's cost). Runtime uses the
existing alternative-selection plan; no solver, retries or new runtime opcode
is introduced.

This accepts **D13, unchanged `Github_trivial/o64859`**, the original builder
progress schema. Tests independently validate all four states, missing common
fields, wrong field types, negative running progress, and state-specific
assertions. Separate finite tests enumerate every valid result, preserve closed
object scopes, check overlapping `oneOf` values, and reject choice products even
through references. Original schema descriptions remain in the artifact; the
compiled domain supplies prompt constraints where source projection is ambiguous.

Supplemental compiler acceptance increases from **15 to 16 out of 25**. This is
CPU evidence, not a new GPU completion or throughput result. See
`experiments/results/pilot_20261126_choice_intersections/`.
