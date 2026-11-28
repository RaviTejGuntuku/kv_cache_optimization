# Follow-up: unresolved schema rows and regex limits

2026-11-24. This refines the proposed conservative profile; it does not adopt new feature support or measure a working generator.

## Result

Of the original **564 unresolved rows**, reference-aware analysis clears **322** as feature-screen candidates and identifies **9** under the existing general-object-uniqueness exclusion. **233 remain unresolved**, now with specific reasons below. No user decision is required to accept these audit corrections.

| Cached suite | Candidate | Excluded | Unresolved |
|---|---:|---:|---:|
| benchson | 132 | 11 | 7 |
| mdonigian | 427 | 65 | 8 |
| ExtractBench | 5 | 0 | 0 |
| JSONSchemaBench-test | 2571 | 187 | 97 |
| SchemaBench-Complex-subset | 659 | 158 | 71 |
| SchemaBench-Escape-local | 629 | 146 | 50 |
| **Total** | **4423** | **567** | **233** |

“Candidate” means no remaining blocker identified by this screen, **not** proven satisfiability, complete translation, semantic-alternative preservation, or guaranteed completion. This is a proposed-profile estimate, not measured implementation coverage. Counts use the saved 5,223-row corpus: Complex is 888 of 936 schemas; Escape is 825 cached `model_schema` entries, not its separate `verify_schema` contracts; Custom is absent. Format enforcement is a separate obligation below.

## What changed

- Resolve embedded resource IDs and static reference targets using an offline registry, respecting reference scope. Preserve assertion siblings; do not expand recursive references indefinitely.
- Stop treating a choice inside a map value as automatically interacting. Retain actual unresolved pairs; clear nested choices under disjoint parent alternatives, and descendant choices under `anyOf` (whose other branches impose no exclusions).
- Follow pure aliases when checking uniqueness. References to general-object item schemas remain excluded under the existing restriction.
- Verify the normalizer on sixteen regression cases: embedded IDs, registry collisions, empty property names, boolean reference targets with sibling assertions, recursion, missing targets, independent choices, and interacting choices.

The reference graph is an analysis representation, not an executable schema compiler. The fixture equivalence checks use Draft 2020-12. Older-draft sibling/reference semantics and all generation obligations still require dialect-aware compiler tests; these counts do not claim a general cross-draft semantics-preserving translation.

## Remaining work, with corpus examples

Counts overlap: a schema may have several issues. The nine new exclusions are not part of the 233 unresolved rows.

| Concrete issue | Rows carrying flag | Corpus example | What resolves it |
|---|---:|---|---|
| Recursive completion under generation limits | 131 | Benchson `o21160` | Compute bounded productivity and feasible stopping choices AOT. Recursion remains a target; a cycle alone is not rejection. |
| Missing/invalid offline reference | 33 | Benchson `azure-iot-edge-deployment-template-4.0`, `clasp`, `pep-723` | Obtain a versioned target or correct a dangling pointer. Do not classify absent dependencies as an unsupported JSON Schema feature. |
| Choice interaction not proved independent | 18 | JSONSchemaBench `Github_hard/o43189`, `JsonSchemaStore/codeship-services` | Trace shared instance constraints. Reject genuine prohibited composition; retain independent nested choices. These flags are not 18 proven violations. |
| Uniqueness item domain not classified completely | 43 | mdonigian `eval-032`, `eval-042` | Includes integer domains, scalar unions and referenced structures. Determine distinct-value capacity under limits and implement exact equality. This is not a reason to ban numeric assertions. |
| Restricted object uniqueness boundary | 10 | mdonigian `eval-398`, `eval-401` | Optional/nested fields require a broader construction than the proposed fixed required primitive-field product. Keep deferred rather than silently support general objects. |
| Regex adapter/construction evidence incomplete | 25 | JSONSchemaBench `Github_easy/o5116`, `Github_easy/o55159` | Exact regex-dialect adapter plus completed automata construction. See rerun below. |
| Matching-item construction | 1 | Complex `watchdogpolska_fajne-dane_campaign_template-schema.json` | Construct distinct item domains satisfying the object-name matching requirement; validate interaction with array requirements. |

**Already excluded:** nine reference-resolved general-object uniqueness schemas, including JSONSchemaBench `JsonSchemaStore/rust-project`. This follows the existing conservative choice; it is not a new ban.

**Recommendation:** retain the current macro decisions. Finish the above construction/proof obligations rather than changing scope merely to make an audit count look cleaner. No evidence here justifies a new arbitrary size cutoff.

## Regex: no 256-state support boundary

The earlier 256-state line was an experimental budget, not a theoretical limit. It has been removed from the recommendation. The graph retains state-size sweeps as sensitivity measurements, without marking 256 as preferred.

The original audit completed 2,544 of 2,580 regular-looking patterns. This follow-up revisited the other **36** with anchor/literal adapter changes and a **five-second measurement deadline**:

| Outcome | Unique patterns |
|---|---:|
| Constructed a DFA and passed 24 JavaScript comparison examples | 18 |
| Adapter still does not handle the syntax | 11 |
| Construction exceeded measurement deadline | 7 |

The largest newly constructed DFA has **6,019 states**; the slowest successful construction took **3.35 seconds** on this machine. An IPv6-related expression produced **3,507 states in 2.29 seconds**. These are individual-pattern AOT measurements, not runtime/token-mask measurements.

The remaining adapter cases include regular constructs such as word boundaries and internal anchors. A library limitation does not make a regular language intractable. No timeout is treated as unsatisfiable or automatically out of scope.

**Conservative accounting:** these 18 successful reruns do not promote additional whole schemas yet. Twenty-four comparison strings are a smoke check, not an equivalence proof for regex transformations or full ECMA/Unicode behavior. The 25 schema-level regex flags remain until the adapter is validated more thoroughly. No partial DFA or truncated language is accepted.

## Benchmark format contracts

A schema's use of `format` and a benchmark's enforcement of it are different questions. Do not call annotation-only generation fully compliant with a benchmark that asserts formats.

| Benchmark | Inspected behavior | Implication |
|---|---|---|
| Benchson | `jsonschema.validate` without a FormatChecker | This compliance path does not assert formats. Semantic scoring can still care about their values. |
| JSONSchemaBench | Draft202012Validator with a FormatChecker | Installed format assertions matter; optional packages determine the available checker set. Custom IP/UUID checkers have the bug below. |
| SchemaBench | Plain validation without a FormatChecker; some tasks validate a separate `verify_schema` | Inspect both schemas before claiming task-level coverage. |
| ExtractBench | Format-aware field scoring, including URI → URL-comparison metric; the inspected LLM-metric validator validates the judge response | Field scoring is not a complete Draft 2020-12 conformance oracle. Use a separate schema oracle for our study. |
| mdonigian | Dataset card describes reference validation with `jsonschema.validate`; an official model-evaluation runner was not verified | Do not infer a complete format policy from the dataset card. Record our evaluator configuration explicitly. |

**Verified JSONSchemaBench issue:** its `ipv4`, `ipv6`, and `uuid` callbacks construct the corresponding Python object but never return `True`. Consequently, valid values such as `192.168.1.10`, `::1`, and `123e4567-e89b-12d3-a456-426614174000` fail. Reproduced with the repository's pinned jsonschema **4.23.0**. Stock FormatChecker accepts all three. A schema containing such a format is not necessarily unsatisfiable: the affected field can be optional or inactive.

Report upstream and corrected-oracle results separately if evaluating affected tasks. Do not silently change the benchmark or count these failures against a generator.

Pinned inspected sources:

- [Benchson compliance metric](https://github.com/BenchsonTheJsonBenchmark/benchson/blob/97f735d96dd572432003838d289ddd48c9468dc6/src/evaluations/metrics.py).
- [JSONSchemaBench evaluator](https://github.com/epfl-dlab/jsonschemabench/blob/8003e8405c4d8d8b327b1eb472c9856297d75493/core/evaluator.py).
- [ExtractBench format scoring](https://github.com/ContextualAI/extract-bench/blob/ca817638852a23bb17ca9aaeb82ccdd29e9af9ca/src/extract_bench/evaluation/schema_config_helpers.py).
- [SchemaBench validation paths](https://github.com/thunlp/SchemaReinforcementLearning/blob/99a2b59a46d9a631d9280f051f82f95559515558/schemabench/bench/schemaBench.py), also `schemabench/SyntaxParser/base.py` at the same commit.
- [mdonigian dataset card](https://huggingface.co/datasets/mdonigian/json-schema-compliance-benchmark).

## Evidence and reproducibility

- [Per-row reference and interaction findings](resolved_scope_reviews.json), keyed by benchmark, schema ID and SHA-256.
- [Updated counts](schema_review_summary.json).
- [Regex reruns](regex_adapter_review.json), retaining original expressions, normalized expressions, construction times and failures.
- [Format bug reproduction](benchmark_format_oracle_check.json), with source hash and dependency version.
- Scripts: `benchmarking/grammar_headroom/resolve_scope_reviews.py`, `review_regex_adapter.py`, and `check_benchmark_format_oracle.py`; regression tests in `test_resolve_scope_reviews.py`.

This pass resolves scanner deficiencies and produces a specific worklist. It does **not** finish the 233 remaining compiler/construction checks, nor measure full compile-time or serving runtime. Those measurements require the corresponding compiler components; DFA size is only one cost proxy.

## Subsequent policy resolution

The [recommended support policy](compiler_support_policy.md) makes collection boundaries explicit and records validated corpus examples. Its proposed optional/nested record extension is measured separately from the feature-screen totals above.

The [final combined-policy report](compiler_support_coverage.md) supersedes these intermediate counts by applying the collection recommendation and source/dialect gates.
