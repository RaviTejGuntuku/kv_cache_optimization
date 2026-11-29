# Eight original rejection cases: evidence and exact extension candidates

Audit2026-11-29. Analysis only; no compiler/runtime changes and no GPU use.
Scope: the ORIGINAL schemas in [tasks.json](../../experiments/specs/targeted_semantic60/tasks.json),
not rewritten witnesses or reduced substitutes. All eight supplied reference
instances pass `jsonschema.Draft202012Validator` (format is annotation in this
check). Thus none of these original rejections is established schema unsatisfiability.

The frozen run has ONE actual preparation record per rejected case: repetition0.
Its cold evaluation is `compiler_rejection`; resident and both conditions in later
repetitions are `not_run_known_rejection`. These are not six independent failures,
not runtime timeouts, and not six retries. No JSON document was generated for them.

## Original diagnostics and current status

Raw preparation base: `experiments/results/20261129_targeted60_l40s/`.
Every path below is relative to that base. Codes/messages are copied from `detail`.

| Case | Raw preparation path | Original code / message | Current evidence, not an end-to-end claim |
|---|---|---|---|
| M-eval-293 | `shard-0/rep-0/preparation/M-eval-293__ours.json` | `UNSUPPORTED_COMBINATION`: Composed conditional consequences are outside the initial policy | Same-controller tree pass now implemented; small numeric-profile tests pass; production preparation unresolved |
| M-eval-274 | `shard-2/rep-0/preparation/M-eval-274__ours.json` | Same composed-consequence message | Same-controller tree tests pass only under explicitly smaller numeric profile |
| M-eval-283 | `shard-3/rep-0/preparation/M-eval-283__ours.json` | Same composed-consequence message | Same limitation on current evidence |
| M-eval-253 | `shard-3/rep-0/preparation/M-eval-253__ours.json` | `CONSTRUCTION_UNAVAILABLE`: Controller must be finite | Infinite string controller still lacks exact partition constructor |
| M-eval-272 | `shard-2/rep-0/preparation/M-eval-272__ours.json` | `UNSUPPORTED_COMBINATION`: Composed conditional consequences are outside the initial policy | Isolated positive presence-group constructor missing |
| T20 | `shard-0/rep-0/preparation/T20__ours.json` | `UNSUPPORTED_COMBINATION` at `#/properties/hives`: Unique item domains containing arrays are outside the initial policy | Explicit front-end ban plus canonical-plan array construction missing |
| M-eval-284 | `shard-0/rep-0/preparation/M-eval-284__ours.json` | `CONSTRUCTION_UNAVAILABLE`: Applicator sibling intersection pending | Root conditional plus anyOf not normalized into supported independent obligations |
| M-eval-287 | `shard-0/rep-0/preparation/M-eval-287__ours.json` | `UNSUPPORTED_COMBINATION`: oneOf branches lack a proved type, required-tag or closed-key partition | Existing exclusivity proof does not account for optional discriminator absence and correlated field presence |

Diagnostic implementation locations (line numbers at audit revision):
`implementation/compiler/validate.ml:49–54`; `lower.ml:1911,2007,2156,2209`.
Current nested-tree implementation is `conditional_tree.ml`, called from
`lower.ml:2212`; regression file `implementation/tests/test_nested_conditionals.py`.
Small-profile tests do NOT prove production numeric-profile preparation succeeds.
The previous M293 production process failure after188seconds had empty stderr and
no retained return code; OOM is a hypothesis, not a confirmed diagnosis or rejection.

## Exact schema meaning and proposed general rules

### M-eval-293, M-eval-274, M-eval-283: one controller, several arms

| Case | Controller domain | Obligations |
|---|---|---|
| M-eval-293 | `inspection_category`: routine, incident, drydock | drydock requires drydock_reports; incident requires incident_reference AND reporting_authority; routine adds neither |
| M-eval-274 | `pattern_family`: dry, nymph, streamer, emergent | nymph requires bead_head_mm; dry requires floating_coating; other values add neither |
| M-eval-283 | `pattern_family`: dry_fly, nymph, streamer, wet_fly, tube | streamer requires weighting_wire_g; nymph requires bead_material AND bead_diameter_mm; other values add neither |

All three controllers are required in these schemas. Properties not required by
an active arm remain OPTIONAL, not forbidden. The nested local `$ref`s in293/283
refer to existing property schemas, not recursive types.

General constructor: validate every guard/consequence, specialize the conditional
tree for each feasible scalar controller value, intersect common consequences,
and emit that controller's branch plan. Cost of branch selection is O(k*t) for
k controller values and t tree nodes, plus ordinary constraint intersections and
child compilation. This does not enumerate a Cartesian product of independent
Boolean choices. Runtime dispatch follows the selected value.

Required negative/alternative tests: every enum value, missing controller, missing
required consequent, optional consequent fields present in another arm, common
consequence constraints, and unsupported cross-controller feedback. The current
small-domain tests cover absence semantics generically even though these concrete
controllers are required. Production numeric lowering, artifact linking and actual
extraction still need to be tested; do not count these cases as finished support.

### M-eval-253: literal versus all other strings

`scoring_mode` is a REQUIRED arbitrary string, not an enum. `precision` requires
`smoke_ring_mm`; every other allowed string requires `bark_crispness_score`.
Examples: a precision record with smoke_ring_mm42.5 is valid; a competition record
with bark_crispness_score8 is valid; each record missing its triggered field is
invalid. Including both measurement fields is allowed.

General constructor: partition the controller language into its intersection with
the guard's literal/enum set and its complement. For this case the two cells are
exactly `{precision}` and `StringLanguage \ {precision}`. Retain the model's actual
nonliteral string, not one representative such as `other`. A finite literal trie
combined with a regular string automaton gives an exact finite-state partition;
compile complexity depends on automaton/trie states, not enumeration of all strings.
Runtime classifies the actual completed controller value and follows the branch.

Negative tests: another arbitrary string, empty string, Unicode/noncanonical escapes
representing precision, omitted required controller, both optional measurements,
and a different-controller constraint outside the accepted rule. Partition decoded
JSON string values, not raw escape spellings. Main obstacle: dispatch currently
requires literal_domain and emits a known value_wire; extend its typed representation
to a language partition plus a value hole. No finite-value restriction is justified
for this equality test alone.

### M-eval-272: gold requires at least one evidence field

Required `case_metal` is one of steel/gold/platinum/bronze. For gold, the exact allowed
presence pairs `(karat_mark, hallmark_image_id)` are `(1,0),(0,1),(1,1)`; `(0,0)` is
invalid. Non-gold adds no presence requirement. Present values still obey their own
schemas: karat_mark is9/14/18 and hallmark_image_id is a string. The source reference
contains BOTH fields; converting anyOf to exclusive choice would lose that answer.

General constructor: an isolated positive at-least-one group over independent
property domains. Track whether one member has been included and whether another
constructible member remains; force inclusion only when needed for completion.
For a group of m fields this needs O(m) sequential state/scan work, not2^m field
subsets. AOT feasibility accounts for required fields and each value domain/budget.
This scope does not imply support for arbitrary overlapping positive/negative groups.

Tests: all three gold alternatives; no-field gold rejection; both fields on steel;
invalid karat; impossible member domain; independent optional complications with
unique strings; cross-coupled presence groups as boundary cases. Preserve every
feasible alternative and normal semantic model choice.

### T20: unique closed records containing ordinary nested arrays

`hives` is an array with minItems1 and uniqueItems. Each hive is a CLOSED object;
`treatment_history` is an optional ordinary array of CLOSED treatment objects.
There is NO rule making `hive_tag` individually unique. Two hives with identical
tags but different frame counts or treatment histories can be distinct valid items.
A shallow hash of the tag, or forbidding treatment_history, would alter the schema.

Current implementation has TWO obstacles: `validate.ml` bans array-containing
unique records before lowering; `canonical_plan.ml` cannot construct Plan.Array or
Plan.Tuple. Existing canonical scalar/closed-record languages and distinct-capacity
machinery are a promising general extension point.

For this finite nesting depth (no recursive references), ordinary nested arrays
still have a REGULAR canonical JSON wire language: delimiters plus concatenation
and repetition of canonical child languages. For an unbounded nonempty array this
is `[` + item + (`,` + item)* + `]`, with an empty alternative when allowed. Actual
min/max item assertions constrain repetition. Thus canonical construction can be
extended compositionally for acyclic ordinary arrays and tuples, then reused by
existing bounded-wire distinct-language counting and finite-exclusion masks.
This is a proposed constructor, not a measured complexity/performance result.

Canonical encoding must identify equal JSON values despite object key order,
escapes and numeric spellings, while retaining every value within declared limits.
Array order is significant. Nested uniqueItems/contains and recursive records need
separate treatment; they are not present in this treatment_history array.

AOT determinization can grow substantially (general NFA-to-DFA worst case is
exponential); do not respond by arbitrary plan-size rejection. Share sublanguages,
inspect actual state growth and preserve explicit execution byte/count limits.
Runtime exclusion and capacity must prevent a dead end, not just detect duplicates
after the model emits a whole object. A hash set can aid equality but is not the
entire construction proof. Reuse the established capacity engine only after proving
its assumptions extend to the new canonical array language.

Tests: exact duplicate records rejected; reordered-object equal records rejected;
same hive_tag with changed other data accepted; changed treatment order accepted
when arrays differ; omitted vs empty treatment_history distinct; equivalent numeric
spellings equal; minItems/cardinality and execution-budget boundary cases. Keep the
original two-hive source extraction as the model-backed acceptance test.

### M-eval-284: the apparent complex condition reduces to two independent rules

Let C mean `hull_keel_condition=corroded`, F mean fractured, and R mean presence of
corrosion_report. Its anyOf means `((not(C or F)) or R) or not C`, hence `not C or R`.
The other root rule independently requires hazmat_certificate_id for tanker.
Crucially: a FRACTURED hull does NOT require a corrosion report in this schema.
The second anyOf arm accepts it. Requiring one would silently strengthen the schema.

Verified using Draft202012Validator with other required fields from the reference:

| hull_keel_condition | report absent | report present |
|---|---|---|
| good | valid | valid |
| worn | valid | valid |
| corroded | INVALID | valid |
| fractured | valid | valid |

General constructor: normalize Boolean predicates over one finite scalar controller
into exact per-value presence obligations, including not of the supported local
predicate. Then combine independent controller components only where their affected
field constraints have known exact intersection. Here vessel_type controls hazmat;
hull condition controls corrosion_report; neither writes the other's controller.
For each component, finite enum evaluation is linear in values times expression
size; no joint4x4 controller table is necessary for these disjoint obligations.
The simplification is a rule-based proof over arbitrary field names/enum sets,
not hardcoding this task or ignoring anyOf. Unsupported interactions remain explicit.

Tests: the table above, tanker missing hazmat, non-tanker with optional hazmat,
malformed report even when optional, required-controller absence, guard absence
semantics in generalized fixtures, and overlap/feedback cases outside the constructor.
Root local value schemas and conditional minLength must still be intersected.

### M-eval-287: optional discriminator and exactly-one presence semantics

Let P be biofilter presence. For the OPTIONAL filtration_mode:

| filtration_mode | Residual oneOf obligation |
|---|---|
| biological or hybrid | P must be true |
| mechanical or chemical | Either presence is allowed |
| absent | P must be false (otherwise both branches match) |

The independent biotope condition says reef requires cobalt_trace_ppb and biofilter,
and biofilter.volume_l must be at least20. Therefore a reef record cannot omit
filtration_mode, but a non-reef record CAN omit it if it also omits biofilter.
Globally requiring filtration_mode would discard valid semantic alternatives.
Mechanical/chemical with biofilter is valid; excluding biofilter there is also wrong.

Independent-validator checks using otherwise valid reference fields:

| biotope | mode | biofilter absent | biofilter present(volume35) |
|---|---|---|---|
| reef | absent | INVALID | INVALID |
| reef | biological | INVALID | valid |
| reef | mechanical | INVALID | valid |
| coldwater | absent | valid | INVALID |
| coldwater | biological | INVALID | valid |
| coldwater | mechanical | valid | valid |

General constructor: partition a finite discriminator INCLUDING its absent state.
Within each cell specialize each branch, then prove exactly-one using a restricted
residual presence predicate. Here each residual is constant or the SINGLE predicate P;
evaluate its two truth values to derive required/forbidden/unconstrained presence.
This is O(k*b) branch evaluations for k discriminator cells and b branches (times
predicate work); it is not a license for arbitrary oneOf plus negation/AllSAT.
Intersect the resulting presence rule with the reef condition and its value bounds
using exact local constructors. The shared biofilter obligation is compatible,
but its presence interaction must be represented, not dropped as 'independent'.

Tests: full table plus hybrid/chemical and all biotopes, volume19vs20 under reef,
invalid biofilter when optional, missing cobalt in reef, absent mode with both-branch
match, additional properties preserved (schema is OPEN), and multiple interacting
presence predicates outside the single-predicate rule. This is more work than simply
removing the exclusivity guard but has a concrete finite partition proof.

## Production acceptance and priorities

1. Finish production preparation for the three implemented nested cases; preserve
   process exit code/memory evidence instead of inferring timeout or unsupportedness.
2. Literal/complement dispatch and isolated at-least-one groups have clear local rules.
3. Normalize M284 and M287 with exact predicate/presence proofs and exhaustive small
   oracle fixtures. They need not entail unrestricted general SAT solving.
4. Extend canonical acyclic-array composition for T20 and validate capacity/exclusion
   invariants. Do not narrow uniqueness to a selected record key.

Every candidate must subsequently pass original-schema compile, tokenizer linking,
disk round trip, runtime conformance, alternatives tests and source extraction under
the PRODUCTION execution settings. This audit establishes mechanisms to investigate;
it does not claim that all eight are already accepted or predict timings.

## Reproduce the independent oracle checks

The full schemas and base instances are the manifest's `schema` and `reference`
fields; no schema rewrite was used. The tested instances are exact deep copies of
those references with only the following property edits. Run from repository root:

```python
import copy, itertools, json
from jsonschema import Draft202012Validator
rows = json.load(open("experiments/specs/targeted_semantic60/tasks.json"))["tasks"]
tasks = {row["id"]: row for row in rows}
ids = ["M-eval-293", "M-eval-274", "M-eval-283", "M-eval-253",
       "M-eval-272", "T20", "M-eval-284", "M-eval-287"]
for key in ids:
    assert Draft202012Validator(tasks[key]["schema"]).is_valid(tasks[key]["reference"])
for hull, present in itertools.product(["good", "worn", "corroded", "fractured"], [False, True]):
    task = tasks["M-eval-284"]
    value = copy.deepcopy(task["reference"])
    value["hull_keel_condition"] = hull
    if not present: value.pop("corrosion_report")
    assert Draft202012Validator(task["schema"]).is_valid(value) == (hull != "corroded" or present)
for biotope, mode, present in itertools.product(["reef", "coldwater"],
                                               [None, "biological", "mechanical"], [False, True]):
    task = tasks["M-eval-287"]
    value = copy.deepcopy(task["reference"])
    value["biotope"] = biotope
    if mode is None: value.pop("filtration_mode")
    else: value["filtration_mode"] = mode
    if not present: value.pop("biofilter")
    residual = (not present) if mode is None else (present if mode == "biological" else True)
    expected = residual and (biotope != "reef" or present)
    assert Draft202012Validator(task["schema"]).is_valid(value) == expected
```

Executed with `.venv-structured-gen/bin/python`; all assertions pass. These checks
verify interpretation of the original schemas, not new compiler acceptance.

## Schema identity

SHA256 uses canonical sorted compact JSON, matching the task manifest.

| Task | SHA256 |
|---|---|
| M-eval-293 | `c8d1e7ca27b74462ad2b990d93cea912a0b1dd9799dfe73f6570cd9dfc622954` |
| M-eval-274 | `fcb9bf7e3bf8bdd854b1e8008e2fd1c66551a986d7390a52daefcd9588b4c261` |
| M-eval-283 | `be712a0d5346b696567e851c091e2c79c5925d4751722f7637e1aff84e3358f3` |
| M-eval-253 | `6417db45e8c6dc0e9232c76f1a82b84bc9af5463b4a37f0de6b72c9928c49f63` |
| M-eval-272 | `06d47c714684300c609a5a23bc8b700428d0c9857e300c677f90d3f3db331eb5` |
| T20 | `4b3cf492453eeb24f86c86da4c9e7ce1a31d1db61ea61dd38c83a16b2ace7506` |
| M-eval-284 | `df4bd292f397c8375e8d6c11eb51b0aea585bc74f1c81a78c22a17632b358cfe` |
| M-eval-287 | `021c134fd754b6c6506ef546e2dafa82ca310f224b28f08395337d553a67ae9f` |
