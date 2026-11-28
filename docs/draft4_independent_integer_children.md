# Draft 4 integers beneath independent child instances

Positive parent alternatives no longer automatically reject an integer field inside a child object. The reference graph distinguishes same-instance evaluation from child-instance evaluation. Integer wire construction still requires plain digits, so `1000` is available while `1e3` and `1000.0` are rejected for an integer hole.

Finite-value and negation scopes remain conservative: their constraints can reach complete descendant values. The graph follows same-instance references when identifying those scopes, including an enum supplied by a sibling conjunct. Same-instance numeric composition and integer type unions remain explicit adapter gaps. This change does not reinterpret legacy integers using modern mathematical-integer validation.

Fifteen Draft 4 tests passed, including referenced child integers, finite ancestor restrictions, negative scopes, numeric budgets and token masks. The unchanged Azure IoT schema now compiles. CacheManager advances to the separate unsupported overlapping-object oneOf boundary.

The unchanged headroom44 audit now accepts **32/44**, including **17/29** schemas with historical constrained-decoder failures. Remaining first blockers: seven unsupported combinations and five unavailable constructions. These are compilation counts, not model completion rates. The corresponding source hashes, compiler hash, settings and whole-schema Azure probes are in `experiments/results/pilot_20261126_headroom44_key_filters_draft4/`.


## Direct integer enums

A dedicated `Integer_choices` IR node now preserves digit-only serialization for direct Draft4 integer enums. Candidate filtering still uses exact JSON-value equality and numeric assertions; byte feasibility uses the actual digit spelling. Expansion happens only after comparing the required digit length against the declared byte budget, so a huge exponent can be rejected without allocating its expanded digits. The runtime uses the existing deterministic literal-choice opcode.

The same wire domain is used when such an enum is an item of a unique array. Generic numeric enums retain their compact spelling, avoiding unnecessary loss of large values that do not require integer syntax. Ancestor finite-object constraints, negation and same-instance integer composition remain explicit adapter gaps; this does not claim those cases are solved.

Thirty-four focused integer-enum, unversioned, literal-choice and legacy-tuple tests passed, including exact byte boundaries, distinct-array wires and a trillion-digit hypothetical integer rejected without expansion.
# Deterministic integer conjunctions

Plain `allOf` intersections of integer type and numeric bounds now use the same
digit-only constructor as a direct Draft 4 integer schema. This includes static
references and nested conjunctions. They no longer trigger the lexical ambiguity
gate merely because `allOf` is present. Ancestor finite values, negation, and
same-instance alternatives remain separately guarded.

For `allOf: [{"type":"integer"}, {"minimum":1000}, {"maximum":1002}]`, the native
runtime accepts `1000`, `1001`, and `1002`, rejects `1e3`/`1000.0`, and reports no
instance within a three-byte limit. Contradictory bounds remain unsatisfiable.
The combined integer, deterministic-intersection, 2019 closure and legacy-tuple
focused suite passes 33 tests.

