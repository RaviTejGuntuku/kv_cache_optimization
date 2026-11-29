# Exact finite JSON choices

Artifact v23 adds typed literal values for numeric, object, and array `enum` and
`const` candidates. String/Boolean/null-only domains retain the existing plan.

The OCaml compiler represents candidates with `Literal_value.t`, using exact
decimal arithmetic and recursive JSON equality. Object order and numeric
spellings such as `1`, `1.0`, and `1e0` do not distinguish values; `true` and `1`
remain distinct. Candidates are deduplicated in first-occurrence order.

Before offering a candidate, the compiler checks its sibling constraints and the
declared numeric profile. The checker covers types, numeric assertions, string
lengths and supported regular patterns, named/additional properties, required
fields and dependencies, property counts and property-name schemas,
homogeneous arrays, item counts, uniqueness, matching
counts, and conditional/Boolean assertions. The existing composition policy
still applies. Unsupported assertions fail explicitly rather than disappearing.

For example, `{"enum":[1,2,3,4],"minimum":2,"multipleOf":2}` offers exactly
`2` and `4`. An enum of object values can be filtered by `required` and
`additionalProperties`; this is finite candidate checking, not general object
uniqueness generation.

At runtime the generator removes candidates that cannot fit the remaining byte
budget. The model chooses an index; the runtime emits the stored exact JSON wire.
No numeric value passes through binary floating-point conversion. A singleton
needs no model call. There is no proposal/retry loop.

Compilation work scales with the explicitly supplied candidates and their
validation cost. It does not enumerate all assignments of a general schema.
Runtime selection scans the candidate wires for budget feasibility and emits
the chosen value. Regex compilation still has its existing complexity.

Isolated `allOf`, `anyOf`, and `oneOf` also combine explicitly finite domains
using exact JSON equality. A candidate survives when it belongs to every, at
least one, or exactly one branch, respectively. This preserves mixed primitive
and structured alternatives without treating numeric spellings or object order
as separate values. Nested same-instance applicator composition remains rejected.

Limits: intersections involving nonfinite domains
and nonfinite matching constructions remain separate work. Unsupported finite
assertion checks (including `unevaluatedProperties`) return
`CONSTRUCTION_UNAVAILABLE`; no broad finite-schema coverage claim is made.

Validation includes independent Draft 2020-12 oracle probes of both accepted and
rejected candidates, exact numbers beyond binary floating-point precision,
numeric profiles, object-order equality, and exact byte limits. This local
extension is not part of the frozen v21 GPU run that achieved 19/19 completions.

The v23 checkpoint passes all 232 Python regressions (165.095 seconds), OCaml
unit tests, and a live workbench HTTP choice round trip preserving the integer
`9007199254740993`. Two earlier tests expecting constructors to be unavailable
were updated to assert the newly supported exact output instead.

The finite-applicator follow-up passes 34 focused regressions, including oracle
probes for all three applicators, mixed scalar/structured domains, empty
intersections, byte-limit pruning, and continued composition rejection.

Property-count/name filtering adds 40 independent candidate-oracle comparisons,
including non-object instances (unaffected), empty objects, false name schemas,
and regular name predicates. All 14 finite-literal and schema-AST tests pass.
This finite-candidate support does not imply a constructor for arbitrary
non-enumerated objects with these constraints.

All explicit `enum` and `const` candidates now use this same checker, including
string/Boolean/null candidates. For example, an enum with an isolated `anyOf`,
`oneOf`, `allOf`, conditional or finite exclusion is filtered AOT, rather than
being rejected just because the candidates happen to be strings. Applicator
composition restrictions still apply before lowering. Scalar-only results keep
the compact `Finite` plan and stable option order, so existing finite-array and
matching constructors remain available. Thirty-six new candidate comparisons
agree with the independent validator; object/array-only assertions correctly
leave non-object/non-array candidates unaffected.

The unified finite-candidate checkpoint passes all 251 Python regressions
(175.052 seconds), plus OCaml unit tests. This later local change is not included
in the frozen `38cec031` Linux/GPU snapshot.

Finite array candidates now support `prefixItems`: positional rules apply to
existing prefix positions, and `items` applies only to the tail. A prefix does
not itself impose a minimum length. `contains` still counts the complete array,
including prefix positions. Forty candidate-oracle comparisons cover these
boundaries, false positional schemas and finite uniqueness checks; all 22
literal/AST/Draft-07 tests pass. This does not yet provide a non-enumerated tuple
constructor.

Structural validation now rejects empty `allOf`, `anyOf`, `oneOf` and
Draft 2020-12 `prefixItems` arrays before finite filtering. A nonempty `enum`
does not make these malformed schemas valid. Separate metaschema checks confirm
the four invalid-schema regressions.

An isolated `allOf` with at least one explicit `enum` or `const` conjunct now
uses that conjunct as a complete finite candidate set. Every candidate is
checked against the whole original conjunction, including supported sibling
assertions, before a choice plan is produced. For example,
`{"allOf":[{"enum":[1,2,3,4]},{"type":"integer","multipleOf":2}]}`
retains both 2 and 4. No witness sampling, branch truncation or runtime search
is introduced. `anyOf` and `oneOf` cannot use this reduction because their other
branches may admit values outside the finite branch.

Object closure remains local to its subschema: an object literal with key `a`
intersected with a separate `additionalProperties:false` schema is unsatisfiable,
not merged into an incorrectly permissive object. Existing composition checks
still run before finite filtering. Forty-four new candidate checks agree with
the independent validator. All 24 focused applicator/literal/Draft-07 tests pass.

Supported `$schema` declarations on isolated applicators no longer cause a
sibling-intersection rejection; unknown dialects remain explicit errors.

This finite-conjunction checkpoint passes all **262 Python regressions**
(183.524 seconds), plus OCaml unit tests. It is later than the frozen v24 GPU run.
