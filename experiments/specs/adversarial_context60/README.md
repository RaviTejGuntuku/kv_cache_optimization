# Current-backend adversarial completion and context admission

Frozen source: the same60-task feature60 manifest used by the active model study;
SHA256 `0b1a81ad582e311bfb432f8bc1215f811427fed7e026161891f0c5f6ac44b295`.

## Matrix and mechanism

CPU only: no model weights or inference. Use production `PreparedSchema`, native
mask2, and `generate_semantic(context_mode="independent", schema_context="omit")`,
with each task's original instruction/source. Four pinned real tokenizers and
exported vocabularies:Qwen3-8B,Qwen3-14B,Mistral7,Nemo12. Do not use the legacy
`adversarial_feedback.py` generation interface for this study.

The selector chooses randomly among currently allowed nonterminating tokens. A
whole token that completes a string/list/object is terminating; numeric/enum
prefixes still require explicit EOS. When only terminating tokens remain, choose
a permitted closing token/EOS. Every selection passes the actual production mask
and acceptance path. This is a completion-resistant trajectory, not exhaustive
exploration of all choices and not a proof of constructor correctness.

Production policy unchanged:4096value bytes,16items,16properties,128key bytes,
128recursive calls,JSON depth3. One seed0. Fresh session per generation; no retries.

For each prepared schema/tokenizer pair:

1. Bound−1: must refuse before native session/model selection.
2. Exact bound: must refuse before native session/model selection (`>=` convention).
3. Model's native context window: admission check; a refusal is tested through the
   full entry point to verify no native session/model selection. **Admitted here
   is not an executed successful document.**
4. Bound+1: smallest admitted context, run the resistant selector and validate the
   final schema-conforming document and zero retries. This may be a synthetic
   window larger than the real model's window and is labeled accordingly.

Constant/no-hole bounds have no positive below/equal contexts; mark those probes
not applicable. Total main matrix:240schema/tokenizer pairs, up to960setting records.

## Observation versus certified budgets

Use120seconds per above-bound CPU execution as an observation guard. This changes
neither acceptance nor schema/answer limits. `observed_incomplete` means the test
stopped observing; it is neither a contract violation nor successful completion.
The guard is checked between decode steps, not a hard interruption of native work.
Compilation/preparation has no time cutoff. Extremely large finite plans may
therefore remain unestablished by this sweep. Do not claim universal completion
from sampling or relabel observation cutoffs as AOT refusal.

Preparation/harness failures, contract/execution failures, invalid/incomplete
outputs, expected configuration refusals, and valid completions stay separate.
Each task record is immutable. Started but interrupted cases are recorded without
retry. One local worker at a time, torch threads1, to fit the8GiB Mac.

## Smoke evidence

Two unit tests pass: termination/EOS and whole-token closure selection, plus real
native byte-reference generation at the admitted boundary and two pre-generation
refusals. RealQwen8/M253 pilot at30seconds: both boundary refusals passed; native
window admitted; above-bound generation hit the observation guard after506tokens.
This is not a successful completion and not a proof of impossibility.

## Run

```
.venv-structured-gen/bin/python -m implementation.adversarial_context60 \
  --model qwen8 --seconds 120 \
  --output experiments/results/20261130_adversarial_context60/main/qwen8
```

Repeat serially forqwen14,mistral7,nemo12. Root owns the running orchestration.
Preparation and each completed task emit progress; outputs include certificates,
source/binary/vocabulary identities, observed token counts and final output.
