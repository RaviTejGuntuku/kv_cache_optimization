# GEPA search review: no measured validation improvement

Evidence root: `experiments/results/20261130_prompt_gepa/`. This review concerns the completed `search-omit-qwen8` and `search-include-qwen8` runs only. It does not include the later trace-feedback follow-up or original-60 confirmation. No raw outputs, scores or generation behavior were changed.

## What actually happened

| Measurement | Schema omitted | Schema included |
|---|---:|---:|
| Completed evaluation documents | 116 | 114 |
| Schema-valid documents | 116 | 114 |
| Automatic semantic pass / fail / unscored | 65 / 34 / 17 | 63 / 48 / 3 |
| Reflection proposals | 18 | 17 |
| Proposals exactly unchanged from their parent component | 13 | 10 |
| Proposals containing a changed component | 5 | 7 |
| Candidates with full validation scores, including seed | 2 | 3 |
| Full validation scores | .75, .75 | .50, .50, .50 |
| Selected candidate | Original seed | Original seed |

These are optimization evaluations, including repeated task/candidate measurements—not 116 or 114 distinct test tasks, and not retries to replace failed documents. Their aggregate semantic proportions are not a fair final benchmark comparison because adaptive search revisits tasks. The unchanged four-task validation set is calendar-event, M219, M283 and M324. Unscored receives no confirmed-pass credit in the objective. Both runs used a 120-metric-call budget and reflection minibatches of three; the reservation rule stopped short of that ceiling.

Sources: each run's `completed.json`, `optimizer/frozen_candidate.json`, `optimizer/events.jsonl`, `reflection/*.json`, and `documents/*/result.json`.

## Why this search was weak

1. **Most proposals did not change the prompt.** For example, omitted-schema reflection 0002 returned the exact existing group question despite receiving a failure and an unresolved case. Only 3/18 omitted and 3/17 included reflection minibatches consisted entirely of confirmed passes, so unchanged proposals cannot be explained solely by all-success feedback.
2. **Changed proposals were mostly generic restatements.** Omitted-schema 0004 appended “Use the source evidence to answer the current question accurately and completely” to the scalar-map question. Reflection 0017 rephrased the existing optional-value rule. Included-schema 0014 added “alignment with reference facts”; those references are evaluation evidence, not available ground truth in the production generation prompt. This wording provides no concrete extraction strategy.
3. **Reflection lacked the observations needed to diagnose the interface.** Actual recorded messages contain candidate text, requested component, task IDs, automatic field errors and raw-file paths. They do not contain the source passage, actual question/answer chain, or mask diagnostics. The reflection model cannot read a filesystem path merely because it appears in text. It therefore sees a mismatch without the context needed to distinguish a bad stem, unsupported answer, valid paraphrase or constraint interaction.
4. **Mutation targets and observed failures can be misaligned.** Omitted-schema reflection 0002 updates `group` while feedback concerns M272's complication-list wording. Reflection 0012 updates `simple_list` while its failures are M304's missing nested maintenance notes; that minibatch even contains M304 twice. An instruction change in a different hole type need not affect the failed decision.
5. **A four-task validation score is coarse.** One case changes the score by .25. Equal scores keep the seed; this is not evidence that all changed prompts behaved identically on every training case. Nor does this bounded search establish that better prompts do not exist.

The frozen scorer remains unchanged. Its diagnostics include potentially valid paraphrases (for example M272's “flyback chronograph function” versus “chronograph”) alongside real omissions. That limits optimization signal quality; it is not a justification to promote unreviewed outputs or weaken constraints.

## A concrete constraint-induced bad continuation

Both runs' `documents/00002/result.json` contain M219. Source says **“Field notes reference C12.”** The optional `/notes_ref` string has `minLength: 10`. Both seed traces produce `C12”` followed by 511 literal `</think>` strings.

The saved vocabulary and per-token masks establish this sequence:

- The model first emits the opening string and `C12` with unblocked argmax choices.
- It then prefers token 1, ASCII closing quote, but that would end a three-character string and is blocked. Token 854, a curly quote, is emitted instead; it is ordinary string content.
- Next the model prefers end-of-turn token 151645, which is blocked while the JSON string is unfinished. Token 151668 supplies literal `</think>` bytes inside the string.
- Across this hole, **513 of 517 argmax choices are blocked**. Mean removed probability mass is **0.98965** with schema omitted and **0.98852** with schema included (raw-logit softmax for greedy decoding).

This is direct evidence that masking diverted a too-short answer into a repetitive but schema-valid string. It does **not** mean the schema demands repetition: the complete source sentence already satisfies the length constraint. A better source-grounded answer is available. The recorded chain establishes a local answer/constraint mismatch, not that every subsequent token was uniquely forced or that weakening the schema is appropriate. This case is a semantic failure even though the automatic prose scorer marks it unscored.

## A different failure not explained by mask pressure

For M283 (`documents/00003/result.json`), the included-schema run selects `streamer` instead of reference `nymph`, and adds weighting wire 0. The `/pattern_family` choice has **zero blocked argmax steps** and mean removed mass approximately **0.00000265**. The omitted-schema seed selects the correct alternative, also with zero blocked argmax steps. Thus “masks caused the error” does not explain this selection. Prompt context can change the learned choice without the mask blocking that choice. This single paired example does not establish a general causal benefit of schema omission.

## Defensible next interpretation

The completed search found **no validation improvement** and retained the seed. It does not demonstrate an intrinsic intelligence limit or general failure of GEPA. A bounded follow-up supplying actual source/question/answer evidence is justified by a concrete information deficit in the original reflection input. It should keep schemas, masks, scoring and held-out tasks fixed and report any gains separately. Repetition must remain a failure; no raw-score rewriting or retries are needed to reach that conclusion.
