# Benchmark composition screening

2026-11-23. Source inspection, not generation experiments or a tractability proof.

## Finding

Most inspected schemas using `anyOf`, `oneOf`, or `allOf` have no observed nesting
of those operators. A blanket nesting ban nevertheless discards useful patterns.
Use this evidence to define a fragment; do not equate nesting with SAT hardness.

## Counts

“Nested” includes operators below other operators through properties/items and
through resolvable root-document `$ref` pointers. Definitions are inspected too.
One-element wrappers are transparent in the final two columns, since an operator
with a single operand has the same assertion as that operand.

| Inspected pool | Total | Has any of the three | Nested, including local refs | Nested, ignoring one-element wrappers |
|---|---:|---:|---:|---:|
| Benchson create/test | 150 | 40 | 9 | 4 |
| mdonigian | 500 | 46 | 0 | 0 |
| ExtractBench | 5 schemas | 5 | 0 | 0 |
| JSONSchemaBench, all ten test source splits | 2,855 | 596 | 154 | 136 |
| SchemaBench Complex, available size-filtered subset | 888 | 332 | 103 | 93 |
| SchemaBench Escape, local model-schema records | 825 | 238 | 84 | 78 |

For example, 36/40 operator-bearing Benchson cases have no observed nesting once
single-operand wrappers are ignored. The equivalent figures are 460/596 for
JSONSchemaBench and 239/332 for the inspected SchemaBench Complex subset.
These are screening counts, not guaranteed acceptance rates.

## What the benchmark examples demand

| Example | Observed pattern | Design implication |
|---|---|---|
| ExtractBench: research venue, finance value, résumé skills | Independent nullable/type-separated `anyOf` alternatives | Direct branch handling covers these composition patterns |
| Benchson `grunt-watch-task` | `allOf` with one `$ref` operand leads to `oneOf` string-vs-array event forms | A raw nesting ban rejects a removable wrapper |
| Benchson `staticwebapp.config` | Single-operand `anyOf` around single-operand `allOf` around a route reference | Normalize wrappers before counting layers |
| Benchson `jasmine` | Root `allOf` composes configuration pieces; a descendant seed field has `anyOf` string/number/null | Useful composition at different instance locations, not automatically global search |
| Benchson `minecraft-texture-mcmeta` | Root `oneOf` animation/fusion; animation frames have `oneOf` integer/object | Nested representation choices are useful; fusion has an external ref not resolved by this audit |
| Benchson `web-manifest-share-target` | `oneOf` on file forms leads through references to a descendant `accept` alternative | Local references conceal useful hierarchical choices |
| Benchson `o27788` | Alternatives on mapping content and children, with referenced alternatives on the same value | Needs a closer compiler-level analysis, not a keyword-only decision |
| mdonigian `eval-302` | Root `allOf` conditional rules plus sibling `oneOf` telemetry representations | No nesting does not mean no interacting constraints |
| mdonigian `eval-318` | Root `anyOf`, `oneOf`, and `allOf` for coordinates, sample kinds, and conditional analysis fields | A single lexical layer can contain multiple simultaneous rules |

After ignoring single-operand wrappers, the same-instance/sibling interaction
screen flags 1 Benchson case, 2 mdonigian cases, 0 ExtractBench schemas,
69 JSONSchemaBench cases, 47 SchemaBench Complex cases, and 36 Escape records.
This screen is narrower than arbitrary descendant nesting. It is not complete:
constraints on different paths can still interact through other keywords.

## Proposed scope rule (superseded)

The following was an earlier proposal. The [selected design](json_generation_design.md#2-selected-feature-scope-decisions)
rejects interacting applicator composition, permits nesting for separate choices,
and does not use compilation budgets or bounded enumeration as its support policy.
The measurements above remain structural screening results, not acceptance counts
for the selected design.

Do not adopt “no nested keyword” as the final rule. Investigate:

1. Normalize redundant single-operand wrappers and resolve bundled references.
2. Keep local alternatives on independent fields, including alternatives inside
   structured alternatives when independence can be established.
3. Keep object intersections that the compiler can merge with exact semantics.
4. Apply a compilation budget or explicit supported-pattern check to overlapping
   alternatives and coupled requirements on the same instance.

`if`/`then`/`else`, `not`, and dependencies can introduce logical interactions
without nesting these three keywords. The screen finds these additional keywords
in 103/500 mdonigian cases, despite zero observed nesting of the three operators.
Thus the empirical result supports a restricted fragment, not a tractability
theorem based on depth alone.

## Method and limits

- Traversal follows schema-bearing keyword locations; it does not count words
  in descriptions, examples, enum values, or property names as schema operators.
- Lexical screening includes unused definitions and optional branches. It does
  not establish that a task's correct answer must exercise an observed feature.
- Reference traversal follows only root-document JSON Pointers. It flags dynamic,
  external, anchor-based, and embedded-resource-scope references as unresolved.
  Cycles stop traversal. No recursive unrolling or full dialect-aware resolution.
- Graph screening includes `$ref` siblings even for older drafts. These counts
  describe potential structural paths, not a dialect-correct evaluation trace.
- Cases with flagged unresolved references: Benchson 6; mdonigian 0; ExtractBench
  0; JSONSchemaBench 8; SchemaBench Complex 31; Escape 36. Cycles are recorded
  separately in the row-level artifact. Absence of observed nesting is not proof
  of absence when resolution is incomplete.
- JSONSchemaBench uses revision `5bd0f4640badc6f3f02df796421d21cb0ca0b141`.
  Benchson/mdonigian and ExtractBench inputs are the downloads documented in the
  [design document](json_generation_design.md#8-evidence-and-reproducibility).
- SchemaBench Complex is the prior November 8 download: 888 of 936 listed files,
  restricted to listed sizes <=70,000 bytes. The 48 larger files and the Custom
  split are not covered. Escape uses all 825 local `model_schema` records; it does
  not audit the separate `verify_schema` constraints or deduplicate records.
- Presence of a pattern does not imply the complete schema is in our proposed
  subset; numeric assertions and other exclusions are separate questions.

## Reproduction and artifacts

Run from the repository root with the previously downloaded source files:

```sh
.venv-structured-gen/bin/python -m benchmarking.grammar_headroom.audit_composition_patterns \
  --extra /tmp/schema-design-audit \
  --output /tmp/schema-design-audit/composition-patterns.json
```

The script runs focused sanity checks for annotations, property names, nesting,
instance-location changes, local references, cycles, siblings, and wrappers.

- [Per-case screening results](composition_patterns.csv).
- [Summary and source-file hashes](composition_patterns_summary.json).
- Source pools: [Benchson](https://huggingface.co/datasets/aviv1ron1/Benchson),
  [mdonigian](https://huggingface.co/datasets/mdonigian/json-schema-compliance-benchmark),
  [ExtractBench](https://github.com/ContextualAI/extract-bench),
  [JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench),
  [SchemaBench](https://github.com/thunlp/SchemaReinforcementLearning).
