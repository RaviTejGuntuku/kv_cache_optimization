# Scalar-map cohort: scope correction and native mask audit

Audited 2026-11-29, read-only. Patch: `f925de68be73aecdb3e62e3ab95660b42468e50d`, against its parent. This note does not change production code, prompts, schemas, or the running cohort.

**The cohort is not a map-only intervention.** The patch also expands the descriptions of scalar unions in existing local-answer requests. Consequently, a task with zero MAP_VALUE calls can change its output. The observed B451 `/host` and B831 `/target/averageValue` prompt differences are consistent with this code path; they cannot be credited to map grouping.

## Complete scope of the native helper changes

| Change | Affected requests/operators | Effect outside maps |
|---|---|---|
| `constraints()` now handles `union` recursively | OPTIONAL_VALUE whose plan is a scalar union; LIST_VALUE and OPTIONAL_VALUE arrays whose described `item` is a union | Previously `{}`, now `{"anyOf":[...]}`. Nested unions expand recursively. This changes prompt text and possibly whether the lowerer adds a separate `source_schema` entry. |
| `constraints()` now describes `object`/`dictionary` | Newly eligible MAP_VALUE | Not reachable in the old scalar/simple-list answer classes: scalar eligibility excludes structured objects, and simple lists require scalar items. It therefore does not add object metadata to arbitrary non-map VALUE/PRESENCE requests. |
| `describe(p)` replaces direct `constraints(p)` | All local answers | For **non-maps**, it passes the original `p` unchanged to `constraints()`. Only maps use the prepared, scalar-call-inlined plan. There is no additional non-map inlining or normalization hidden in `describe()`. |
| `map()`, `scalar_reference()`, `inline_scalar()`, `map_plan()` | Empty-declared open objects with scalar additional values; dictionaries with scalar domain values, including scalar static calls/unions | Eligibility checks add work during traversal. Actual plan transformation is map-only. Existing `scalar()` and `list()` definitions are unchanged. |
| `prepare()` checks maps first | Eligible map subtrees | It prepares one local map template and stops descending that subtree. Ordinary scalar/list preparation remains byte-for-byte unchanged. This changes setup cost/memory, even if a prepared optional map is later omitted. |
| `run()` routes eligible maps to `local_answer()` | New MAP_VALUE instead of decomposed key/value decisions | Intentional granularity change. Optional maps still have their existing inclusion decision; they are not conflated with the missing sentinel. |
| Request kind/role | MAP_VALUE and `role=scalar_mapping` for maps | Non-map kinds remain OPTIONAL_VALUE or LIST_VALUE; no new role is added to them. The “Required list omitted” internal invariant text becomes “Required local value omitted”; this is not normal output behavior. |
| `set_procedures()` at startup | Map eligibility and scalar-call inlining | Stores a pointer to the already validated procedures. It does not rewrite non-map artifacts or alter their masks. |

For list metadata, recursion currently occurs only through the explicit `item` member. Thus ordinary arrays and distinct arrays with union items can change descriptions. Tuple `prefix` and partitioned matching-domain metadata are not newly traversed by this patch. Existing compact descriptions remain incomplete summaries; they are not the enforcement mechanism.

## Why the non-map enforced language did not change

This conclusion follows from the actual data flow, not from assuming that a metadata field is harmless:

1. For a non-map scalar/list node, `prepare()` still constructs `Prepared(node, node.completion_max_bytes or budget)` from the **same original constructor node**. The `StreamFrontier` implementation was not modified in this commit.
2. `start()` is unchanged: clone that prepared frontier, apply the same byte budget, and optionally union the same missing-sentinel frontier. The missing constructor and its 16-byte allowance are unchanged.
3. `local_answer()` obtains its frontiers **before** constructing `schema_constraints`. `describe()` is read-only and returns JSON metadata; its result is not fed back into any frontier.
4. Native `mask` unions `f.mask(vocabulary)` results, `accept` advances those frontiers, and `finish` requires frontier completion. All of these code paths are unchanged. The registered vocabulary, EOS handling, and completion-bound calculations are unchanged by this patch.
5. The Python local-answer path uses `LocalAnswerEngine(runtime, vocabulary, eos, ...)`; it does not compile `schema_constraints` into a replacement mask. The lowerer does use those constraints when rendering the question, so conditioning changes even while the native language remains fixed.

Therefore, **for the same non-map constructor, byte budget, vocabulary, and consumed prefix, its allowed tokens, EOS eligibility, and completion accounting are unchanged by f925**. This is a source-level equivalence argument, not a newly executed exhaustive token-language comparison.

That qualification matters: changed prompt text can produce different earlier choices, different prefixes, or different remaining document budgets. Later masks in two end-to-end traces can consequently differ without any modification to the underlying enforcement algorithm. We must not claim that every observed mask or whole-run execution path is identical.

The map intervention itself deliberately changes answer boundaries and serialization interaction: it applies the existing stream constructor to a complete map instead of eliciting key/value/count decisions separately. It is appropriate to test its schema soundness and semantic effect, but the non-map equivalence argument above is **not** a proof that the old and new complete map token languages are identical under every operational limit.

## Interpretation of the running results

- Label the cohort **atomic scalar maps plus expanded union constraint descriptions**, not a clean map-only ablation.
- B451 and B831 can exhibit a direct non-map prompt effect. Other map-free tasks with optional scalar unions or described union items are potentially affected too; observed divergence is not required to establish exposure.
- Even an identical immediate question may see different conversation history after an earlier changed answer. Classify direct metadata exposure separately from downstream changes.
- Preserve the frozen run and report paired outcomes. A gain on a map-bearing task cannot automatically be attributed solely to grouping; a gain on a map-free task is especially not evidence for grouping.
- This audit does not recommend removing useful metadata, weakening masks, rerunning, or modifying the active experiment. Isolation of causal contributions requires a separately declared future comparison.

Evidence inspected: the complete native diff of f925; `LocalAnswers::{prepare,start,describe,constraints}`; `Executor::{local_answer,run}`; local-answer selection in `implementation/semantic_question_generation.py`; and metadata projection in `implementation/semantic_question_lowering.py`. The audit scope is the native helper patch and its current consumer path, not an assertion that every unrelated commit between GPU cohorts was identical.
