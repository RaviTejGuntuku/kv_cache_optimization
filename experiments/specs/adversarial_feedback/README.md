# First CPU feedback test: refusal to terminate

This is an authored internal conformance suite, not a semantic benchmark or a
worst-case search. No model weights, prompts, logits, or GPU are used. The saved
Qwen3-8B vocabulary comes from revision b968826d9c46dd6066d109eabc6255188de91218;
its byte mapping and EOS ID are consumed directly and hashed in the results.

## Contract

Compile with the production OCaml compiler, certify finite construction limits,
prepare and seal production native masks, and execute the interactive C++ runtime.
At each hole, randomly sample allowed nonterminating token transitions. EOS is
always terminating. For quoted strings/structured values, a token completing the
JSON value is also terminating, including tokens containing content plus closure.
Indices, counts and numbers require explicit EOS: an accepting prefix is not an
end-of-answer signal. Escaped quotes and partial UTF-8 do not count as closure.

When no allowed nonterminating transition remains, the feedback controller
chooses the lowest-ID allowed token and records it as a runtime-forced token.
The native budget-aware masks must already have preserved a valid completion;
there is no retry, truncation, repair, or illegal EOS injection. This controller
is in the CPU harness; this experiment does not claim it is wired into live LLM
serving. The production masks and document runtime are exercised unchanged.

## Limits and interpretation

Default local limits: 32 wire bytes per otherwise unbounded value, four items,
four extra properties, 24 key bytes, eight recursive calls. Explicit schema bounds
may supersede defaults according to the existing completion-certificate policy.
Numeric profile: six significant digits and orders -4 through 4. These are
finite generation domains, not full arbitrary JSON value coverage.

Each hole gets its production certified allowance (wire-byte bound + EOS, or
index/count digits + EOS). The document has derived byte and hole-count bounds.
There is no shared request-token cap in this strict test. Forced completion starts
before the last token when necessary, not after the budget has already expired.

Run three fixed seeds per schema. Independently validate each scalar value hole
and final document. Report compiler rejection, preparation failure, execution
failure, runtime failure, invalid output and valid completion separately. Save
all outputs, per-token actors, budgets, counts, binary/vocabulary hashes and seeds.
Partial results are saved after each schema. Timings include diagnostic overhead;
they are not serving performance numbers or model probability-mass measurements.

## Run

```sh
.venv-structured-gen/bin/python -m implementation.adversarial_feedback \
  --tasks experiments/specs/adversarial_feedback/tasks.json \
  --vocabulary experiments/results/20261127_concise_context_rerun/smoke/gpu-0.vocabulary.json \
  --seeds 3 --output experiments/results/cpu_adversarial_feedback/value-suite.json
```

Any task manifest with `id` and `schema` can be supplied; `--ids` selects cases.
The twenty authored tests span strings/lengths/regex/Unicode, 100-way enum indices,
numbers/ranges/multiples, arrays/tuples/uniqueness/matching, conditionals and keys.
Broad benchmark runs follow the smoke/value suite. Passing random samples is
empirical feedback, not a proof of correctness or semantic-alternative preservation.

## Initial CPU findings (2026-11-28)

- `value-suite.json`: 20 authored schemas x three seeds = **60 valid completions**.
  366 generated tokens, including 112 controller-forced tokens. No sampled value
  or document violated its schema. The null schema is deterministic (zero holes).
- `experiment1-expanded.json`: eight selected Experiment 1 schemas. T12, S06,
  S07, S10 and S11 passed all three seeds (**15 valid completions**). T01, T06 and
  B-kb_451_Normalized failed strict preparation, before any selector token:
  `Unconstrained JSON lacks an explicit finite structural domain`.
- These three are **not compiler rejections or token exhaustion**. Their open
  objects admit unconstrained additional values; strict certification encounters
  an unconstrained JSON plan. Do not hide this by setting additionalProperties
  to false. The completion-certified open-value support needs implementation or
  an explicit supported-subset decision.
- Current evidence supports the tested scalar/collection constraints under the
  declared finite domains, not full conformance proof. It does not justify
  dropping regex, numeric or string constraints. No semantics were tested.
- The 100-option enum exposes preparation overhead because the strict linker
  prepares every smaller index menu. This is an AOT optimization target.

Results are in `experiments/results/cpu_adversarial_feedback/`. The four original
headroom tasks in Experiment 1 have not been run by this first CPU cohort.

## Follow-up implementation

The open-value preparation gap is fixed by lowering each unconstrained JSON
subtree to shared, child-first bounded procedures. All six JSON types remain
available; at nesting depth zero, arrays and objects may be empty. The explicit
`max_json_depth` policy defaults to 3 for these subtrees; number/profile, value,
item, key and property bounds remain in force. Source schemas and predicates
are unchanged. A bound is a declared generation restriction, not proof that all
unbounded JSON instances are representable.

`open-json-v2.json` reruns the three earlier preparation failures: all nine seeded
attempts complete validly. Original failures remain in the earlier cohort.
Tests cover every JSON type, nested arrays, child-first shared procedures and
production strict sequential integration.

The shared `completion_control.py` now serves CPU and live paths. Live strict
mode 2 deterministically forces singleton admitted transitions and records them;
when multiple legal transitions remain it preserves model preference. The native
mask still owns budget reachability. Modes 0/1 are unchanged. CPU integration
exercises the live code path; no new GPU model-inference validation is claimed.

Baseline results and qualifications:
[CPU baseline diagnostic](../../results/cpu_adversarial_baselines/README.md).

## Headroom completion and final CPU status

`headroom-v2.json` completes the remaining four Experiment 1 cases:
benchmark-stress-26, benchmark-stress-12, benchmark-control-04 and
benchmark-control-19. All four pass all three seeds: **12/12 valid completions**.
Stress-12 exercised 89–280 holes and 736–1,219 tokens per seed. Diagnostic CPU
execution was roughly 110–120 seconds per seed; this is not model latency.

Across the separately versioned cohorts, every selected Experiment 1 schema now
has three valid attempts: five in experiment1-expanded.json, three fixed open
schemas in open-json-v2.json, and four in headroom-v2.json. This is not a single
frozen-commit 36-attempt experiment; retain the cohort distinction for reporting.
The initial authored value suite remains 60/60 valid completions. The combined
regression invocation passed 71 tests, including baseline selector tests and
production sequential integration. No GPU or learned-model semantic measurement
was performed in this follow-up.

Completed: open-value finite certification, all four missing headroom checks,
XGrammar/llguidance CPU comparison, and production live-path singleton completion
control with CPU integration coverage. Next validation is actual model inference,
not another claim that randomized CPU sampling proves correctness universally.
