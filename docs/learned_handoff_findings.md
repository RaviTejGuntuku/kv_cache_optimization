# Learned handoff: current evidence

The scalar-hole prototype has a schema-correctness path, but repeated questions
can lose the association between facts belonging to one source entity. Schema
independence does not establish semantic independence. The dependency graph must
not be used as proof that context can be dropped or values selected independently.

Original T19 supplies three accession batches. Its first batch is BATCH-001,
120 samples, collected in 1998, orthodox physiology. With the same Qwen3-8B,
plain/XGrammar/llguidance whole-document generation preserved all source facts;
our scalar-hole interface did not.

| Interface experiment | Schema outcome | Source-fact outcome | Model tokens |
|---|---|---|---:|
| Initial prefix | Terminal duplicate-field rejection | Wrong first year (2012) | 63 |
| Initial concise | Terminal duplicate-field rejection | Wrong first year (2020) | 111 |
| Initial compact | Terminal duplicate-field rejection | Incomplete | 43 |
| Corrected concise extra-fields question/context | Valid document | Wrong first year and third physiology | 115 |
| Corrected compact | Terminal duplicate-field rejection | Incomplete | 86 |
| Corrected concise, reasoning on | Token-budget failure | Never reaches the disputed fields | 2,048 |

All are distinct development runs, with no retries within a request. The changed
question asks only for missing additional fields rather than asking for an entire
object. That fixes the repeated-field failure for concise prompts, but not entity
binding. For the wrong year answers, recorded retained token mass was effectively
one, providing no evidence that masking forced the wrong fact.

## Consequences for implementation

- Keep schema conformance, successful completion and source-fact accuracy separate.
  A terminal runtime rejection is safe failure, not successful task completion.
- Preserve the original failed runs. Do not replace them with the best tuned prompt.
- The next hole-granularity experiment should jointly ask for related record
  values, with deterministic field names/structure and an exact local response
  kernel. This is distinct from parallel filling and does not require enumerating
  global satisfying assignments. Its runtime implementation remains pending.
- Reasoning per scalar has a substantial token cost. Investigate explicit bounded
  reasoning or fewer grouped calls; do not enable unlimited per-hole reasoning as
  the default based on this evidence.
- Additional-field handling still has a syntax-only mask followed by semantic
  collision rejection. A prompt improvement does not remove this implementation
  gap; stronger key exclusion belongs in the native constructor/mask contract.

Raw artifacts and independent analyses are under
`experiments/results/pilot_20261125_interfaces` and
`experiments/analysis/pilot_20261125_interfaces`.

## Experimental grouped record proposals

An opt-in `--group-records` ablation now requests one complete flat array-item
record from the model, then deterministically projects its fields into the
existing native plan. It is limited to explicitly typed scalar fields without
conditional/applicator/ref dependencies inside the record. Unsupported shapes
keep the ordinary scalar interface.

**This is not the exact composite-hole production kernel.** The group mask
currently enforces object syntax; an independent schema check precedes native
replay. Any invalid proposal terminates the request, without retry or repair.
Optional presence and enum indices derive from the proposal. Extra keys are
separated from declared keys. Exact numeric normalization changes spelling only.
Completed native records and final output are checked against the proposals, so
profile-pruned values cannot silently become null or disappear. Raw grouped
responses and their actual token costs remain in the trace; deterministic reuse
makes no model call and consumes no model tokens.

This experiment tests whether grouping fixes entity binding before investing in
the exact native group mask. It is off by default and must not be presented as
proof of construction-only group enforcement. The completed source-fact checks
remain the same as for the scalar runs.

The first grouped T19 run (`t19-grouped-records.json`, client source `01511a25`)
completed in 148 model tokens and passed both independent schema validation and
the unchanged all-source-facts rubric. Reasoning was off; there were no retries.
This is one development example, not evidence of general semantic accuracy.
Whole-document baselines also passed T19; the result repairs our prior semantic
regression rather than establishing a baseline correctness advantage.

## Broader concise-interface checkpoint

The [November 26 checkpoint](../experiments/results/pilot_20261126_original_checkpoint/README.md)
completes 11/19 original generation tasks with schema-valid documents, rejects
four unsupported schemas, and has four model/handoff failures. All five expected
compiler errors match. T03/T14/T19 are valid but fail source-fact checks. Earlier
prefix successes on T12/T14 remain separate; selecting the best prompt per task
after observing the answer would not be a valid single-system score.

A three-task follow-up clarifying permission for explicitly requested generated
values did not resolve T07/T11/T12. Prompt wording alone is not established as a
fix. The next correctness work must address hole granularity, source-fact
preservation, exact extra-key construction and the remaining uniqueness domains.
