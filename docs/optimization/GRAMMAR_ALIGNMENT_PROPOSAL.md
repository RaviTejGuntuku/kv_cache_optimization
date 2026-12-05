# Optional grammar alignment for hole decoding

Status: PROPOSAL ONLY, 2026-12-05. Await user approval before implementation.
Existing masks, generation defaults, schemas and experimental results stay unchanged.

## Paper and its relevance

[Park et al., Grammar-Aligned Decoding, NeurIPS 2024](https://arxiv.org/html/2405.21047v2)
distinguishes feasible continuations from their probability under the model.
ASAp improves future-validity estimates across repeated samples; its exactness
result is asymptotic, not a finite-run semantic-correctness guarantee.
[Official implementation](https://github.com/ebmoon/transformers-GAD) is a logits
processor with a reusable sampling trie. Our proposal below is a bounded-lookahead
adaptation, NOT a claim to reproduce ASAp or inherit its convergence theorem.

## Current code and proposed boundary

`implementation/mask_modes.py::MaskEngine.mask` obtains the hard allowed set,
measures removed mass and preserves allowed logits. Its zero-logit probe explicitly
rejects masks that alter allowed logits. `semantic_question_generation.py::
LocalAnswerEngine` separately handles grouped answers through the native frontier.
The session applies the engine before sampling. Completion masks constrain both
schema validity and feasibility within the remaining allowance.

Keep these constraints authoritative. Add a separate probability-reweighting
layer, not an alternative grammar compiler or a weakened constraint mask:

    raw logits -> certified allowed set -> optional alignment weights
               -> reapply certified allowed set -> select -> commit once

Proposed configuration: alignment=off (current default) or bounded_lookahead.
This is independent of mask modes 0/1/2. Initially permit alignment only with
full constraint mode 2; baseline modes remain available unchanged.

## Proposed algorithm

Let h be the exact prompt plus generated token prefix, s the complete constraint
state, and r the remaining hole allowance. Define C(h,s,r) as the probability
that an ordinary model continuation ends in a valid local answer within the
declared limits. This is a hole-level distribution, NOT the model's distribution
conditioned on a complete JSON document or semantic correctness.

At a token decision use:

    q(t | h,s,r) proportional to p(t | h) * allowed(s,r,t) * C_hat(h+t,s',r-1)

Proposed bounded approximation:

- Invalid or budget-infeasible transitions contribute zero.
- A valid explicit terminal EOS contributes one; an accepting prefix without EOS
  is not automatically terminal.
- Unexplored feasible prefixes start with estimate one.
- Expanding a prefix queries the model there and its certified next-token set.
  Back up the sum of original model probabilities times child estimates; do not
  renormalize over allowed children before computing this sum.
- Initially explore at most depth two, with at most four new model-prefix queries
  per committed token and sixteen total per hole. These are tunable computation
  budgets, not schema-support cutoffs or restrictions on permitted answers.
- Choose expansions deterministically by current weighted path mass, breaking
  ties by token ID. Reuse explored nodes on the committed path. Unexplored tokens
  remain permitted; exploration priority is not top-k truncation.
- Use log-space weights. Keep a positive numerical floor for feasible branches;
  if score computation fails numerically, use the unchanged hard-mask distribution
  and record a fallback. Never turn an invalid transition back on.

This approximation may favor unexplored branches and may miss distant constraints.
It is neither exact conditional sampling nor a promise of better semantic answers.
For greedy selection it is a ranking heuristic, not sampling or global MAP search.

## Concrete motivating example (invented probabilities)

Schema: {"type":"string","enum":["AX","BY"]}.
For illustration assume character-sized tokens and an already emitted opening
quote. The model assigns P(A)=0.6, P(B)=0.4. After A it assigns P(X)=0.01;
after B it assigns P(Y)=0.9. Assume closing quote and EOS then have probability1.

Both initial letters pass the hard mask. Ordinary masked selection favors A,
then must force the unlikely X. A lookahead score gives A weight0.006 and B
weight0.36, so normalized probabilities become about1.64% versus98.36%.
Both answers satisfy exactly the same schema. The probability ranking changes.
Real tokenization, including multi-character tokens and EOS, must be handled
through the existing tokenizer-linked transitions, not this character toy.

## State isolation and correctness obligations

Speculative queries need isolated model KV and isolated mask states. They must
not call the live LocalAnswerEngine.accept, trigger a real EOS handoff, consume
live answer budget, update uniqueness sets or alter committed semantic choices.
Each probe obeys the same context and remaining-token bounds as its hypothetical
committed path. Extra queries increase compute and memory, not live context length.

Preserve the existing allowed set exactly. Any model selecting any permitted token
must retain the existing bounded-completion invariant. Reweighting cannot repair
an unsound compiler or mask, and the present outstanding completion gates remain.
Only one answer is committed per hole; no document regeneration or validation retry.
There ARE additional model forward passes and hypothetical prefixes; report them.

Initial implementation would cover cloneable scalar/finite-domain engines.
Grouped lists/maps use the current mode until native frontier snapshot/restore is
implemented and tested. Record alignment coverage and fallback sites explicitly;
do not silently describe a partially aligned document as fully aligned.

## Compilation, linking and caching

Compiler keeps the same plan and constraint semantics. Linker may expose immutable
transition data and forkable mask states; model-dependent future scores cannot be
computed from a DFA alone because different token histories have different logits.
Schema/tokenizer artifacts remain reusable across tasks. Alignment state is separate,
keyed by model/revision/precision, exact input token IDs, local constraint state,
remaining allowance and sampling configuration. Do not reuse probability estimates
merely because two requests share a schema or reach the same DFA state.

Runtime overhead is at most sixteen extra model-prefix queries per hole for the
proposed initial profile, plus hard-mask queries, bookkeeping and KV storage.
Use transient candidate KV and retain scalar tree statistics instead of keeping
all branch KV indefinitely. Measure query count, speculative tokens, peak memory
and wall-clock overhead; actual batching benefits are an experimental question.

## Benchmark and approval scope

Before GPUs: exact finite toy models with enumerated target distributions, token
shards, EOS/content-plus-closure cases, mask-support equality, snapshot isolation,
zero-lookahead equivalence, adversarial completion and context-boundary tests.

Then compare off versus bounded_lookahead on identical frozen tasks, prompts,
models, artifact-cache settings and answer/context limits. Reasoning remains off.
Keep greedy comparison for continuity; additionally use seeded sampling at the same
positive temperature with no top-k/top-p truncation for distributional diagnostics.
Greedy results alone cannot establish alignment of a sampling distribution.

Measure schema-valid completion, admission/failure categories, semantic accuracy,
output latency, preparation time, extra model queries/tokens, committed tokens and
memory. Separately record hard-mask removed mass, alignment weights and total-
variation change from hard-mask-only probabilities at the SAME prefix. On tiny
enumerable languages measure distribution distance to the exact conditional target.
Across generated outputs report raw-model log likelihood with length; neither higher
likelihood nor smaller removed mass establishes factual correctness.

Approval requested: implement the bounded-lookahead alternative above, leaving the
current default untouched. Full multi-sample ASAp is a separate possible experiment
requiring explicit agreement to internal repeated hole sampling and its extra cost.
