# Proposed 60-task coverage stress suite

**We can demonstrate 30 verified contrasts, but only2 are compilation rejections.**
A fresh CPU scan of 556 qualifying external tasks found XGrammar 0.2.8 accepted 554
and rejected 2. Most differentiating features are silently weakened constraints,
not rejected schemas. The workload must preserve that distinction.

| Final 60 | Count |
|---|---:|
| XGrammar compilation rejection; ours accepts |2|
| XGrammar admits a schema-invalid counterexample; ours blocks/cannot construct it |28|
| Shared-coverage controls |30|
| Our compiler acceptance and Qwen tokenizer preparation |60/60|
| Exact original-reference native reachability |59/60|
| Remaining source-equivalent schema-valid representation |1/1|

Sources: 37 mdonigian extraction tasks,20 Benchson create/train descriptions,3 Benchson
create/test descriptions. All source schemas, prompts and references are unchanged.
This is a targeted development stress suite, with26 original 60 tasks reused; it is
not held-out generalization or representative sampling. No model results selected
these cases.

## Compelling separating examples

| Upstream task | Source task | Separating result |
|---|---|---|
| Benchson o19187 | Extract a job trace and resource usage | XGrammar rejects a wide integer upper bound even though the source job ID is 12345. Our compiler and native generator reproduce the reference. |
| Benchson sp_18_Normalized | Extract a nested person's social profiles | XGrammar rejects the Twitter-ID bound near 2^63. Our compiler accepts. The current numeric profile cannot emit the 19-digit numeric reference, but the unchanged schema permits a string ID; that source-equivalent output is reachable. |
| mdonigian eval-255 | Extract cheese-aging records | With rind_microlattice=true, culture_lineage is required. Deleting it is independently invalid but admitted by XGrammar through EOS; our runtime still requests it. |
| mdonigian eval-052 | Extract cave survey markers | Repeating a waypoint violates uniqueItems. XGrammar admits the duplicate; our native value acceptance rejects it. |
| mdonigian eval-392 | Extract a mushroom-foraging GPS trace | Repeating a whole closed GPS record violates uniqueItems. XGrammar admits it; our native generator rejects it. This is not uniqueness-by-business-ID or general array-containing-record uniqueness. |
| mdonigian eval-361 | Extract a radio contact log |14195.05 kHz violates `multipleOf: 0.1`. XGrammar admits it; our numeric language rejects it. |
| Benchson sp_332_Normalized | Extract a structured processing error | An overlong version string still matches the version regex. XGrammar admits it because it ignores the combined length constraint; ours rejects it. |

Full unchanged schemas, references, invalid diagnostics and provenance are in the
[task index](../../experiments/specs/feature_coverage60_candidate/TASK_INDEX.md).
These invalid diagnostics are separately authored mutations, **not modifications to
or outputs from the extraction workload**.

## What this does not establish

- No GPU generation has run on this newly selected suite. CPU language-admission
  evidence is not a claim that a cooperative model necessarily emits the invalid
  counterexample, nor a measured accuracy/latency advantage.
- No positive source tasks were found for dependentRequired, matching-count arrays,
  propertyNames, prefixItems, evaluated closures or activated recursive references
  in the inspected policy-compatible pools. Do not claim full-feature coverage.
- Semantic source reviews exist for 60 tasks, but 34 new task IDs still need an
  executable scoring adapter. Existing 26 rubrics can be reused only with the
  recorded input/schema/reference identity checks.
- One compiler-accepted shared control failed production preparation because its
  derived metadata exceeded the host integer representation. It was replaced by
  unchanged eval-140; the failure and replacement are preserved. No time/plan-size
  cutoff was introduced.

## Recommended paper role

Use this as a **feature-focused coverage/reliability cohort**, separate from an
unselected semantic-quality cohort. Report acceptance, independent schema validity,
completion and semantic correctness separately. State 2 actual rejections and 28
accepted-but-unenforced cases, rather than claiming XGrammar rejects half the suite.

Evidence and reproduction:
[README](../../experiments/specs/feature_coverage60_candidate/README.md),
[selection](../../experiments/specs/feature_coverage60_candidate/tasks.json),
[CPU preflight](../../experiments/specs/feature_coverage60_candidate/runtime_preflight.json).
