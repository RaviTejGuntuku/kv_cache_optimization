# Next constructor: uniqueness without enumerating values

Implementation status: the `value-plan-v16` constructor now handles numeric
uniqueness under an explicit numeric profile. Original T05 reference replay and
exhaustive small-domain tests pass; live GPU validation remains pending. T08/T09
still need the closed independent-record product admitted by the support policy.
A finite decimal profile does not make its potentially enormous domain an
explicit list of choices.

## Staged implementation

1. Canonical finite-profile integer language, capacity-by-wire-length table and
   exact finite-word exclusion. Validate T05 before extending the item type.
2. Canonical string domains under the existing length/byte limits.
3. Closed acyclic records with independent fields, including optional and nested
   independent records. Preserve whole-record equality, not uniqueness of an ID.
   Array-valued fields and unsupported dependencies remain rejected.

## Compiler contract

Build a regular language with **one canonical wire per supported JSON value**.
For integers, a uniqueness-specific numeric constructor chooses a shortest
fixed/exponent spelling, with a deterministic tie break. The existing scalar
constructor can retain its alternate spellings. Record keys have a fixed order;
optional-field presence remains a choice. No convenient witness replaces the
domain. If any child lacks an exact canonical language, reject this constructor.

Count accepted canonical words by byte length up to the document limit, using
DFA dynamic programming. These are distinct-value capacities, without enumerating
values. For a maximum feasible array count N, saturating each count at 2N is
sufficient: at most N prior values can be removed, leaving enough information to
answer every remaining capacity query of at most N. Prove this bound in tests
against uncapped small domains before using it.

The capacity histogram gives the minimum total bytes for any k distinct values:
take the cheapest available lengths first. Include commas and brackets separately.
Reject impossible minItems/capacity/budget combinations before model calls.

## Serial runtime contract

Keep the accepted canonical item wires and their length histogram in the array
scope. Subtract used values, select a feasible item count, and expose all feasible
fresh values through the item mask. For remaining item budget B and n items,
reserve the minimum cost of n−1 currently available values. Any fresh candidate
within the resulting byte allowance is safe if the n-item state was feasible:
if it uses a reserved cheapest value, its cost plus the next n−1 cheapest values
is exactly the already feasible n-value minimum; otherwise the reservation is
unchanged. Recompute the reservation after accepting the item.

Subtract previously used words with a trie overlay on the base DFA. A prefix
still matching an excluded word stays in the overlay; after divergence it returns
to the unchanged base automaton. Only terminal excluded words lose acceptance.
Share the base token transitions and completion tables. Recompute completion
information only for the finite overlay, including EOS/token and byte budgets.
This is bounded automaton bookkeeping, not SAT, numeric solving or retrying.
Measure its cost before extending from short integer wires to record wires.

## Required checks

- Exhaustive small domains: enumerate all legal distinct lists and verify none
  are dropped and no duplicate list is admitted, including exact byte budgets.
- Equal numeric spellings collapse to one value; shortest spelling preserves
  feasible values at tight budgets. Values sharing a record ID can coexist when
  any other field differs. Reordered record keys do not create new values.
- Too many requested items fail before generation; every offered count and token
  has a completion under the declared limits.
- Original T05, then T08/T09, unchanged. Report scripted reachability and live
  semantic success separately; compare primitive/record mask cost as N grows.

## Implemented numeric slice (v16)

`Numeric_profile_language.Canonical` retains one shortest supported fixed or
coefficient/exponent spelling per exact value, with fixed notation winning ties.
Ordinary scalar domains retain both spellings. This preserves semantic values and
their minimum byte costs; it does not enumerate a convenient subset of integers.
`Finite_capacity` computes saturated counts over the DFA, independently by wire
length. The typed `Distinct_array` plan carries the canonical numeric domain,
capacity histogram, feasible count interval, and exact minimum cost per count.
The compiler derives the maximum count from the declared document-byte budget.
Insufficient capacity within the numeric profile returns `NO_INSTANCE_WITHIN_LIMITS`,
not an unsupported-feature error or an unproved global unsatisfiability claim.

At load time, C++ checks the supplied histogram and count costs against the DFA.
For each item it reserves the cheapest remaining distinct suffix, exposes all
fresh values within the resulting allowance, and records the accepted canonical
wire. The mask session adds only a trie of excluded prefixes; divergent prefixes
return to the shared immutable base DFA. Its token/EOS completion table accounts
for exclusions and both remaining token and byte budgets. Separate sessions do
not share exclusions. Repeated values, aliases and malformed wires fail atomically.

There is no SAT solver, retry, or full-domain enumeration. Runtime exclusion work
still grows with the total bytes of previously used values and the reachable
vocabulary edges at their prefixes. The prototype also replays/validates plans on
each native call; persistent execution and incremental overlay updates remain
serving work. No GPU latency or throughput improvement is claimed for this new
constructor before measurement. Numeric `contains` interactions, string domains,
and unique records remain separate implementation gaps.

Checks include all permutations over integers 8–11 at multiple tight byte
budgets, saturated-capacity queries versus enumerated small languages, numeric
alias collisions, forged metadata rejection, short exponent spellings at tight
budgets, exhaustive exclusion-mask continuations, session isolation, and a native
mask-to-generator test that chooses two fresh values without retrying.

## Next implementation gate: closed independent records

T08/T09 must compare whole records, not just an ID field. Extend the same
canonical-domain constructor to closed objects with independent fields:

- Build a canonical wire language from the typed plan: fixed field order,
  optional fields preserved, canonical numeric leaves, canonical UTF-8 string
  spellings, and nested independent closed objects. Do not enumerate records or
  optional-field subsets. Reject unsupported dependencies explicitly.
- For unbounded string leaves, retain a compact cyclic base DFA and compute
  capacity only up to the declared document-byte limit. Do not unroll a separate
  DFA state for every byte budget or impose a new string-value sample.
- Reuse the exclusion overlay and cheapest-distinct-suffix accounting. Excluding
  one record must not exclude another record that shares its ID but differs in
  another field. Distinctness must be semantic, including numeric equality.
- Verify all records/arrays in small domains, optional/nested fields, Unicode
  string canonicalization and tight budgets, then unchanged T08/T09 reference
  replay and live source-fact tasks. Record-hole model granularity remains an
  explicit semantic-quality experiment; no retries or post-validation repairs.

This gate is pending; the v16 numeric constructor does not claim record support.

## Closed-record and string implementation (v17)

The typed `Canonical_plan` pass now constructs canonical domains for independent
closed records, nested closed records, scalar strings, numeric-profile leaves,
finite leaves, and unions of those shapes. Record keys use a global lexical
order, so overlapping union branches cannot count reordered versions of the
same object twice. Optional fields remain alternatives in the regular language.
Dependencies, open records and array-valued items remain explicit gaps.

`Canonical_string` encodes Unicode scalar values as UTF-8 with canonical JSON
escapes and decoded-character length bounds. String literals, regex wires and
key/scalar byte costs agree with the native serializer, including U+007F.
Unbounded string languages remain cyclic compact DFAs; capacity is computed
only through the declared byte limit, without expanding a DFA state per byte.
The native loader verifies that the histogram spans that complete declared
limit. Whole-record holes use the exact native DFA mask, not the syntax-only
JSON fallback. Numeric and Unicode aliases cannot produce extra distinct items.

All 183 regression tests passed at the record-constructor checkpoint, including
unchanged reference replay for 18 original generation schemas. An additional
focused adapter test verifies that composite holes select the exact DFA. The
former negative test for string uniqueness was updated because that feature is
now supported. Live GPU validation of the record constructor is still pending.

## v18: native additional-key construction

Open objects no longer ask the model for an entire extra-fields object. After
named slots, the engine repeatedly offers `finish object` or `add field`. Adding
one field creates a canonical string key hole, then a value hole at that key.
Declared keys (including forbidden or omitted named properties) and keys already
emitted by this object are excluded by the native DFA/trie mask. The engine writes
colons, commas and braces. Arbitrary additional values still use the existing JSON
value hole; this change does not claim native structural construction of all JSON.

Before offering `add field`, the runtime checks the shortest available key plus a
one-byte value and required punctuation against the remaining document budget.
The shortest-key computation searches the product of the fixed 16-state canonical
string codec and a finite exclusion trie. Its state space is linear in excluded
key bytes (with constant codec/alphabet factors); it neither enumerates values nor
solves schema constraints. The codec is schema-independent and initialized once.
A newly emitted field consumes positive space, so this loop is byte-bounded.
All key values and field counts fitting the declared budget remain available;
serialization is canonical, but the compiler does not pick the key or its value.

Tests exercise declared/previous-key masking through actual native mask sessions,
Unicode and escape aliases, exhausted short-key domains, exact byte boundaries,
large numeric value lexemes, and unchanged-reference replay. This is separate
from v17's frozen GPU collection comparison; v18 GPU validation is still pending.

## v19: unrestricted JSON structure

The `Any_json` plan operation is now a parametric native constructor. It offers
only JSON types whose minimum output fits the available bytes. The learned model
chooses the type; the runtime then uses native number/string/finite-value holes,
array count and item steps, or object field/key/value steps. No unrestricted
whole-JSON-text hole remains in the native execution path. The experimental
whole-record proposal adapter remains separate and disabled by default.

The artifact declares `max_unconstrained_nesting: 128`. This counts containers
selected through `Any_json` along a path, independently of statically planned
containers. At that bound, number/string/boolean/null choices remain; container
choices are not offered. This is an explicit internal generation limit, not a
JSON Schema restriction. Array suffix reservations, fresh-key exclusion, and
remaining output bytes apply at every recursive step. Model token and call limits
are additional operational limits and can still cause explicit failure; this is
not a claim that every model request finishes successfully.

The type choice is committed as context for subsequent scalar questions.
The initial v19 implementation used the unrestricted JSON-number language for
these descendants; v20 closes that profile-consistency gap as described below.


## v20: consistent numeric limits for unrestricted descendants

A typed plan traversal identifies whether `Any_json` or open-object values are
reachable. When a numeric profile is supplied, the compiler builds one shared
unrestricted-number DFA under that profile and emits it in the artifact. The
native structural constructor uses this domain for numeric descendants at every
nesting level. Plans without unrestricted descendants avoid this extra DFA build.
Without a numeric profile, unrestricted numbers retain the JSON-number language.

This is the same explicit numeric generation profile used by constrained numeric
fields, not a new JSON Schema assertion. Tests cover root values, array items,
and additional object values; exact decimals inside the profile remain reachable,
while excess precision and out-of-range exponents fail native admission. A
one-byte output budget still permits zero. This does not change the frozen v17
or v18 GPU snapshots.
