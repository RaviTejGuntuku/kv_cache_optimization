# Exact numeric constructor profiles

Implementation checkpoint: artifact v15. This implements the explicit numeric
representation limits required by design §20.2; it does not select a universal
precision or exponent cutoff.

Supply the optional fourth compiler argument:

```sh
implementation/_build/default/compiler/compile.exe schema.json 8192 \
  '{"significant_digits":16,"min_order":-12,"max_order":12}'
```

The profile describes exact finite decimal values:

- At most `significant_digits` significant digits after removing insignificant
  leading/trailing zeros.
- For nonzero values, `min_order <= floor(log10(abs(value))) <= max_order`.
- Zero belongs to the profile, then is filtered by the schema.

There is no binary-floating-point arithmetic. Bounds, exclusive bounds,
`multipleOf`, and mathematical integrality are intersected exactly in OCaml.
Without this argument, existing callers retain their previous numeric support;
no numeric profile is silently selected. The profile is serialized in the
artifact and experimental run metadata. It currently governs explicit
number/integer constructors, **not numbers inside delegated unconstrained JSON
holes**. The global serialized-document byte bound still applies everywhere.

## Construction and runtime

The compiler enumerates coefficient lengths and decimal scales, not numeric
values. Digit-DP states track position, bound-prefix relationships and a modular
residue. Prefixes unable to reach a valid multiple are removed ahead of time.
Normalized coefficients avoid redundant trailing-zero representations. Both
fixed-point and coefficient/exponent spellings are retained, including short
forms such as `1e3` and `123e-5` under tight byte budgets.

The finite automaton is minimized by exact bottom-up merging of identical
residual languages. The runtime receives an ordinary byte DFA. A safe upper
bound on its wire length reduces token/byte completion-table allocation; it
does not truncate the value domain. Tokenizer-specific tables are still prepared
lazily before each new hole domain in the diagnostic adapter; moving all such
preparation before request execution remains serving work.

`NO_INSTANCE_WITHIN_LIMITS` means the profile/budget contains no permitted value;
it is not a claim that the original schema is unsatisfiable. Empty profile-limited
alternatives are pruned while live branches remain available. Proved contradictory
schema bounds still produce `UNSATISFIABLE_SCHEMA`. Memory/stack exhaustion has a
separate `COMPILE_RESOURCE_EXHAUSTED` outcome, never an unsatisfiability conclusion.

## Examples

| Schema | Profile | Included | Excluded |
|---|---|---|---|
| `{"type":"number","minimum":0,"maximum":1,"multipleOf":0.03}` | 3 digits, orders −3…3 | `0`, `0.03`, `0.3`, `0.99` | `0.31`, `1.02` |
| `{"type":"number","exclusiveMinimum":10,"maximum":20,"multipleOf":0.125}` | 4 digits, orders −3…3 | `10.25`, `19.5`, `20` | `10`, `10.1`; `10.125` exceeds this profile's four significant digits |
| `{"type":"number","minimum":0.00001,"maximum":0.00001}` | 2 digits, orders −2…2 | none | Reports `NO_INSTANCE_WITHIN_LIMITS`; a wider profile can represent the value |
| Same impossible numeric alternative in `anyOf` with `{"type":"null"}` | Same profile | `null` | Does not falsely reject the entire union |

Validation exhaustively compares small complete profile domains against an
independent decimal-aware JSON Schema validator. Tests cover bound rounding,
noninteger multiples, negative values, shortest exponent spellings, profile
exhaustion, nullable/optional/conditional alternatives and native runtime checks.
Cost sweeps are development diagnostics until run against a frozen compiler;
large precision/order ranges and modular products can still be expensive AOT.
This feature does not establish full original-suite coverage or learned-model
semantic accuracy.

## Frozen original-suite compilation checkpoint (2026-11-25)

Source `4f1399c6`; numeric profile: 16 significant digits, orders −12…12;
8,192 document bytes. The readiness runner copies and hashes the compiler before
running tasks, so later builds cannot change the measured executable.

- **14/19 generation schemas compile:** T01–T03, T06–T07, T10–T17, T19.
- **5/5 designated failure cases** return their expected error codes.
- Remaining generation blockers: T04 legacy dialect; T05 primitive integer
  uniqueness; T08/T09 general object uniqueness; T18 regex whitespace classes.
- Measured per-schema compiler subprocess times were 0.004–0.672 seconds across
  all 24 tasks on the local Mac. These are single observations, not a throughput
  or serving benchmark. The measurement timeout was not reached.

The earlier no-profile checkpoint compiled 6/19 generation schemas. The new
14/19 result is conditional on the explicit numeric profile, not unrestricted
numeric-domain support. Compilation success does not establish semantic task
success; GPU generation is assessed separately.

Raw measurements: `experiments/results/pilot_20261125_numeric_profile/frozen-readiness.json`.
The separately labelled `invalidated-exploratory-readiness.json` must not be used:
its compiler was rebuilt during measurement.

A later frozen checkpoint, source `b3aafd1c`, also implements ECMAScript `\s`
through character and UTF-8 automata. It compiles **15/19** generation schemas
(T18 is newly accepted), and still returns all five expected rejection codes.
All 15 reference documents pass scripted native replay. This is not a 15/19
live-model success claim. Raw compilation results are
`experiments/results/pilot_20261125_numeric_profile/whitespace-frozen-readiness.json`;
see [whitespace semantics](regex_whitespace_support.md). The four remaining
first blockers are T04's dialect and T05/T08/T09's uniqueness constructors.

## Numeric uniqueness follow-up (v16)

Frozen source `029fcdcf` accepts 16/19 original generation schemas and returns all
five expected error codes. T05 is newly accepted, without changing its schema.
See [frozen coverage](../experiments/results/pilot_20261126_original_checkpoint/v16-readiness.json)
and [the uniqueness implementation](symbolic_uniqueness_implementation.md).
All 178 local Python unit/integration tests and OCaml tests pass at this
constructor checkpoint. T05 reference replay is scripted reachability, not an
LLM correctness result. The new GPU comparison is pending; the prior 11/19
concise-interface completion result remains a separate frozen v15 run.
