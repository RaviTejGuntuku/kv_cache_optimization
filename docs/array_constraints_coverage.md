# Array uniqueness and matching: benchmark evidence

2026-11-24. Source inventory of 5,223 cached schemas, not a compiler acceptance
or performance measurement. Inputs are hash-checked against the existing corpus
inventory. Scope and missing files match [the conditional audit](conservative_conditionals_coverage.md).

## 1. Which benchmarks actually use the keywords?

Counts are schemas with explicit occurrences in schema locations, including
definitions and conditional branches. `uniqueItems` counts only literal `true`.

| Pool | Total | `uniqueItems: true` | `contains` | Written `minContains` | Written `maxContains` |
|---|---:|---:|---:|---:|---:|
| Benchson | 150 | 9 | 0 | 0 | 0 |
| mdonigian | 500 | 47 | 4 | 0 | 0 |
| ExtractBench | 5 | 0 | 0 | 0 | 0 |
| JSONSchemaBench | 2,855 | 34 | 2 | 0 | 0 |
| Complex subset | 888 | 95 | 5 | 0 | 0 |
| Escape local model schemas | 825 | 115 | 2 | 1 | 2 |

**All written `minContains`/`maxContains` occurrences lack a sibling `contains`.**
They occur in Escape row 111 (`keywords.maxContains`) and row 364
(`$defs.port.properties.range.minContains/maxContains`). In Draft 2020-12 these
keywords have no effect without `contains` in the same schema object. They are not
evidence that these cases exercise matching-count enforcement.
[Specification §§6.4.4–6.4.5](https://json-schema.org/draft/2020-12/json-schema-validation#section-6.4.4).

## 2. Unique item types demanded

Schema counts below overlap: one schema may contain several distinct-item arrays.
Classification follows simple local `$ref` chains where possible. It is not a
complete semantic type analysis of compositions or reference scopes.

| Pool | Enum/const items | String items | Object items | Composed item schema |
|---|---:|---:|---:|---:|
| Benchson | 3 | 5 | 1 | 1 |
| mdonigian | 6 | 32 | 7 | 0 |
| JSONSchemaBench | 9 | 26 | 11 | 11 |
| Complex subset | 17 | 62 | 26 | 26 |
| Escape local | 24 | 72 | 30 | 17 |

There are also number/integer items, array-valued items, tuples, unions, unconstrained
items and unresolved cases; full declaration distributions are in the data artifact.
Enum masking alone does not cover the observed demand.

Actual examples:

- Benchson `embrace-config-schema-1.0.0`: unique networking-domain **objects**, with
  `domain_name` and `domain_limit`. Uniqueness applies to the whole object.
- mdonigian `eval-226`: unique judging-panel objects, requiring `judge_id` and
  `certification_level`. Two objects with the same judge ID but different certification
  levels can be distinct under the schema; do not impose uniqueness by ID.
- JSONSchemaBench `clang-format`: `QualifierOrder` must contain the string `"type"`.
- mdonigian `eval-242`: nested `contains` tests in a conditional guard inspect
  collection sites and their substrate arrays for unknown edibility. This is more
  than counting scalar enum values. Its predicate does not itself require `edibility`;
  the compiler must preserve the actual missing-field semantics.
- mdonigian `eval-301`: a conditional branch requires a sample matching a numeric
  chlorophyll threshold. This also intersects our separate numeric-assertion exclusion.

Full originals and checked examples: [array_constraint_examples.json](array_constraint_examples.json).

## 3. Overlapping matching requirements

No direct same-array conjunction of multiple `contains` predicates was found by
flattening local `allOf` and simple local references. This is **not a proof of no
semantic overlap**: conditional scopes, ancestor constraints and unresolved references
are not fully combined. Escape row 665 uses the same tag-matching predicate in a
consequence and a guard; nested `contains` also occurs on different array levels.
No measured requirement for arbitrary simultaneous matching-count interactions is
established by this inventory.

Constructed example, not a benchmark case or a revision of the applicator policy:

```json
{
  "type": "array",
  "maxItems": 2,
  "items": {"enum": ["red", "blue", "green"]},
  "allOf": [
    {"contains": {"enum": ["red", "blue"]}, "minContains": 1, "maxContains": 1},
    {"contains": {"enum": ["red", "green"]}, "minContains": 1, "maxContains": 1}
  ]
}
```

| Instance | Valid? | Matching counts (first, second) |
|---|---|---|
| `["red"]` | Yes | (1, 1) |
| `["blue", "green"]` | Yes | (1, 1) |
| `["blue"]` | No | (1, 0) |
| `["red", "blue"]` | No | (2, 1) |

One red item contributes to both counters. After red, no additional enum value is
safe; after blue, green completes the array. Separate counters are sufficient to
store state, but choices must account for an item's entire match vector. The example
is small and straightforward, not a claim of unavoidable expensive runtime solving.

## 4. Runtime design implications and empirical questions

- Enum uniqueness: mask used indices (and any other index denoting an equal JSON value).
- String uniqueness: maintain a trie/automaton of decoded values already used. After
  `"cat"`, disallow closing another `"cat"`, not the prefix `cat`: `"caterpillar"`
  remains possible. Escaped equivalents such as `"\u0063at"` denote the same value;
  raw token-sequence exclusion alone is insufficient. Token transitions may include
  both content and a closing delimiter, so checks operate on decoded transitions.
- These constraints intersect the existing value language and budget. A prefix must
  still have an unused legal completion; blocking duplicate termination alone does
  not prevent dead ends under length/pattern constraints. Compile suitable machinery
  and maintain scoped state; do not equate feasibility of the initial schema with
  feasibility after every value.
- Object uniqueness needs whole-value equality independent of key order. A set can
  recognize duplicates; preventing them during a whole-list call needs additional
  generation machinery. Do not invent per-key uniqueness semantics.
- Compare strong prompting, prompting plus local constraints, and validation/retry
  as empirical alternatives. Measure duplicate rates, match-count violations,
  completion, semantic quality and latency. Prompt-only success rates do not imply
  a correctness guarantee; label retry/failure behavior separately.

## 5. Reproduction and limits

Run `.venv-structured-gen/bin/python -m benchmarking.grammar_headroom.audit_array_constraints`.
[Machine-readable results](array_constraints_audit.json) contain per-location schemas,
classification issues and source hashes. The overlap example was checked with
`Draft202012Validator`; whole-object uniqueness was checked on the actual `eval-226`
item schema and its uniqueness rule, excluding unrelated array-length constraints.

Traversal counts explicit schema locations, not strings in descriptions/examples.
It includes unused definitions; it does not fully resolve external refs, embedded
resource scopes, or dialect-specific reference sibling behavior. Nonstandard renamed
keywords such as `_uniqueItems` are not counted as `uniqueItems`. Item constraints
in other conjuncts may refine these rough type categories. No keyword-presence count
is claimed as effective coverage or evidence of output violations. Complex omits
48 files; Escape is the local model-schema split, not all published suites.
