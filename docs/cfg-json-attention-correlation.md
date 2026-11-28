# CFG / JSON attention correlation headroom study

Status: implemented and run on 2026-10-20. The execution record below supersedes
older planning estimates and proposed analyses elsewhere in this document.

## Executed scope

Five frozen conditions (locks, short/long connection arrays, nested people,
radio configuration), each unconstrained and XGrammar-constrained, greedy
Qwen3-4B with full KV and no output-token cap. XGrammar 0.2.8 uses ordered object
properties (`any_order=False`, `strict_mode=False`); this is not a test of every
possible schema decoding implementation. Regex-dependent tasks are excluded.

The separate approved RunPod A100-SXM4-80GB session costs $1.79/hour, with a
3 h 15 min absolute cap and lifecycle guard enabled. The pilot includes setup,
measurement, local verification and repair. Both pilot and study raw artifacts
are copied to the Mac before analysis. Pilot prompts and main v2 prompts are
separate; v2 explicitly prohibits duplicate object keys in both modes.

Raw capture at step t consists of the final query's attention row for all 36
layers × 32 query heads, raw vocabulary logits before the grammar mask, selected
token IDs, consumed-prefix positions, timings, and (constrained runs) the mask.
Step zero is the final prompt query predicting the first output token. Later
queries consume one output token and predict the next. Backend bf16 attention
is stored losslessly expanded to float32; logits are float32. Full prefill square
attention and intermediate-layer vocabulary logits are not captured.

Prefix-only CFG/schema observations are reconstructed locally. LLM token shards
use character-span overlaps with grammar terminals. Multiple direct production
owners remain mixed; unstable decoding alignment remains unknown. Completed
production status is updated from prefix evidence only. Invalid-prefix structural
attention groups are unknown, not zero. Schema branch candidates are conservative:
complete values receive exact branch validation; partial values are not claimed
to receive complete semantic pruning. Format constraints are annotations.

Published analyses include per-head live/completed attention, depth versus mean
attention distance, depth versus raw next-token entropy, required-count versus
single-delimiter closure mass, branch count versus entropy, and a selected-token
curve explicitly pooled across all layers/heads. Closure mass includes only tokens
whose decoded text is optional whitespace, one closing brace/bracket, and optional
whitespace, and whose extension closes one syntactically valid container.
It is not the probability of every possible completion or all valid tokens.

The exploratory prediction check uses a fixed 16-step future mean attention target,
pooled across layers/heads. A standardized ridge baseline (lambda 1) uses current,
historical/recent attention, age, and context length. The augmented version adds
completion, token/current depths, and role indicators. Whole schema families are
held out; short/long connections are held out together. No significance or
absence-of-signal claim follows from five conditions. Matched completion-event
causal tests and eviction interventions are not performed.

Implementation and frozen inputs: `experiments/specs/cfg_json_attention/` and
`benchmarking/grammar_headroom/correlation_*.py`. Main raw run:
`experiments/results/20261020T123200Z__cfg_attention_study/`.


## Objective and scope

Measure how parser state relates to attention across every layer and query head,
and to next-token output probabilities, during full-KV generation.
Test whether structural state helps predict future attention beyond attention
history. This is an observational study, not a mechanistic explanation or a
causal test of eviction damage.

- No eviction or cache compression. The unconstrained arm has no grammar mask; the comparison arm applies XGrammar after the model forward pass.
- Initial tasks are JSON generation under supported JSON Schemas, including
  alternative branches. Code generation is a possible later extension.
- Exclude tasks requiring regex matching: `pattern`, `patternProperties`, and
  regex constraints reached through nested schemas or resolved references.
  Do not silently remove these constraints to make a task eligible.
- General enum-progress, uniqueness, and pattern-state features are outside the
  initial feature set. Branch discriminators such as `const` remain supported.
- Only include tasks whose applicable constraints the observer can handle for
  the claimed exact measurements. Otherwise mark coverage unknown explicitly.
- Freeze grammar, schema dialect, tokenizer/model revisions, duplicate-key
  semantics, and feature definitions before collection. Duplicate-key behavior
  is still an implementation decision; it affects irreversible branch rejection.
- Existing approximate schema-derived grammars are not exact schema oracles.

## Timing and standardized records

At step t >= 1, generated tokens y_1 through y_t have been consumed.
Parser state describes exactly that prefix. The attention row comes from
processing y_t and the output logits predict y_(t+1).
Step 0 is the final prompt position predicting y_1, with an empty output prefix.
Processing a closing delimiter and predicting it therefore occur at different
steps. Final-token processing, if needed for a final observation, must be labeled
as an additional forward pass rather than an ordinary generation prediction.

Use shared request IDs, generation-step indices, and absolute model-token
positions. Attention additionally uses layer, query-head, and key-position IDs;
output distributions use vocabulary IDs. Prompt positions have no output-JSON
parser annotations and are marked separately.

Use documented categorical values, integers for counts, and explicit
`not_applicable`, `unknown`, and `invalid_prefix` statuses rather than conflating
them with zero or false.

- Per-token view: features for every encountered output token j <= t at step t.
- Per-step view: one description of the current prefix.
- Instance record: shared state for one production/value/container occurrence.
  Tokens reference it; it is not another tensor dimension.
- Store fixed annotations once and state changes with effective steps. Derive
  per-token/per-step views when needed rather than materializing quadratic
  duplicate metadata.

## LLM tokens versus lexemes

Maintain text spans for both model tokens and grammar lexemes and link them by
overlap. A lexeme may span model tokens; one model token may span lexemes or
productions. Preserve multiple span annotations rather than forcing a single
label. Attention cannot be exactly apportioned among shards inside a model token.

Keep partial lexemes provisional at their actual emission steps. Record when
later text establishes boundaries; never backdate that knowledge. For example,
a number can extend until a delimiter establishes its end. The exact decoder
offset/shard representation remains to be selected and validated.

## CFG parser features

| Feature | Meaning | Measurement scope |
|---|---|---|
| Lexeme role | Key, string value, number, literal, specific punctuation, or whitespace; multiple roles for mixed tokens. | Each encountered token at every step; usually fixed once identified. |
| Innermost production type and ID | Rule and particular instance containing the token. No full ancestor membership. Preserve unresolved candidates or span-specific memberships. | Each encountered token at every step; usually fixed once identified. |
| Innermost production completed? | Whether its instance has completed by the current step. | Each encountered token at every step, derived from instance timestamps. |
| Token nesting depth | Number of enclosing objects/arrays at the token location; span-specific when it crosses a boundary. | Each encountered token at every step; fixed once established. |
| Current nesting depth | Number of currently open objects/arrays. | Once per step. |
| Current parse state | Grammar progress, including unfinished lexemes and candidate expected components. | Once per step. |
| Current container type | Object, array, or none. | Once per step. |

Prefix syntax validity is a quality flag: incomplete/extendable, complete, or
invalid. After syntax failure, unfinished production statuses are unclassified;
do not continue labeling them live. Previously established completion remains
historical fact.

Each production stores its rule and start/completion positions and steps.
Freeze which grammar rules define innermost membership. A number production may
complete while its enclosing array remains open; local completion does not mean
all enclosing structures are complete.

## JSON Schema features

| Feature | Meaning | Measurement scope |
|---|---|---|
| Expected value types | Permitted types for the current value; preserve per-branch restrictions when they differ. | Once per step for the current value. |
| Required fields remaining | Required names not yet encountered and their derived count; preserve differing branch requirements. Presence is separate from value validity. | Once per step for the current object; not applicable without an applicable required-field constraint. |
| Branch operator | `anyOf` requires at least one matching branch; `oneOf` requires exactly one. | Fixed per branch group, stored once. |
| Branch candidate state | Each branch is still a candidate, ruled out, or unknown. Candidate means not ruled out by supported checks, not proven continuation feasibility. | Each active branch group at every step. |
| Completed branch-match result | Which branches the completed governed value actually satisfies. | Per branch group when its value completes. |
| Schema permits closure? | Whether closing the current container now satisfies applicable schema and branch constraints: yes/no/unknown. | Once per step; not applicable when immediate closure is syntactically forbidden. |

Branch state belongs to the governed value/container instance. Tokens reference
that instance when joining schema state to attention. Remaining branch count is
derived. `allOf` combines requirements rather than representing alternatives.
An unresolved branch carries conditional requirements: do not union them into
one unconditional required-field set.

Example, under a declared no-duplicate-keys task contract:
after `{"kind": "email",`, an email/SMS `oneOf` can retain the email branch and
rule out SMS, with `address` outstanding. Immediate closure is syntactically
forbidden by the trailing comma, so closure admissibility is not applicable.

## Attention: raw capture

Record the post-softmax attention row A[layer, head, step, key_position] at every
layer and query head, before any dropout, over all available prompt/generated
positions including self. Run in evaluation mode. This is the sole raw numerical
attention feature; do not substitute head averages, top-k entries, or summary
statistics for these rows. No Q/K/V vectors, attention-output vectors, or residual
activations are required by this design.

Store request, step, query/key absolute positions, layer/head IDs, available-key
counts, and capture dtype. Verify instrumentation against the ordinary full-KV
path before scaling. Step 0 captures the final prompt query; complete prefill
attention matrices are not included in the initial scope. Consequently the trace
does not reproduce policies whose scores require attention from all prefill queries.

Rows are ragged as context grows. Recording the full rows once preserves all
layer/head detail and supports subsequent analysis. Storage grows as
O(L H (P N + N^2)) for P prompt positions and N generated queries. Choose pilot
lengths to fit this capture contract; any later sampling or reduced retention
must be explicitly documented, not silently substituted for full capture.

## Attention: derived later

| Feature | Meaning | Scope |
|---|---|---|
| Current attention weight | Direct lookup of the raw weight to position j at step t. | Layer × query head × step × key position. |
| Past cumulative attention | Sum of recorded weights to j strictly before t. | Same scope. |
| Recent mean attention | Mean over a fixed preceding window, excluding t; only steps where j existed are eligible. | Same scope. |
| Attention entropy | How diffuse the current attention row is. | Layer × query head × step. |
| Mean attention distance | Attention-weighted query-to-key distance in model-token positions. | Layer × query head × step. |
| Attention grouped by parser state | Mass or mean weight on positions with a given role, depth, or innermost-production completion state. | Layer × query head × step × analysis group. |
| Future attention | Attention received over a fixed future horizon; used as a post-run prediction target. | Layer × query head × reference step × key position. |

Keep eligible observation counts, group sizes, token distances, and context length
as controls. Preserve mixed-token labels explicitly; overlapping groups are not
an additive partition. Fix windows before the confirmatory analysis. Future
windows truncated by sequence end must be marked with their observed lengths.
Historical predictors exclude the attention being predicted. Future attention and
later parse decisions must never be used as prefix-time predictors.

## Output logits: raw capture

| Raw record | Meaning | Scope |
|---|---|---|
| Final output logits z_t(v) | Full vocabulary logits before temperature, penalties, masks, top-k/top-p, or other sampling transformations. | Step × vocabulary ID. |
| Emitted token ID | Token actually selected from the prediction at step t, namely y_(t+1). | Once per prediction step where emission occurs. |
| Decoding settings | Temperature and all other sampling/logit transformations, plus seed where applicable. | Once per request unless changed; changes carry effective steps. |

Record dtype and vocabulary/tokenizer revision. These are final model outputs,
not intermediate-layer logit-lens measurements. Full logit storage is O(N V).
Probabilities and summary metrics need not be saved as duplicate raw arrays.

## Next-token probabilities: derived later

Compute base probabilities p_t(v) = softmax(z_t)(v) using numerically stable
softmax. If analyzing the actual sampling distribution, reconstruct it separately
from the recorded transformations and label it distinctly.

| Derived feature | Meaning | Scope |
|---|---|---|
| Base probability distribution | Probability for every vocabulary token before sampling transformations. | Step × vocabulary ID. |
| Output entropy | Uncertainty across the base distribution. | Once per step. |
| Emitted-token probability | Base probability of the token actually emitted next. | Once per step where emission occurs. |
| Syntax-legal probability mass | Sum over tokens whose entire decoded continuation preserves syntactic viability; EOS requires permitted termination. | Once per step with an exact tokenizer-aware check. |
| Schema-compatible probability mass | Sum over tokens compatible with supported schema constraints. Only report as exact when membership is exactly decidable; otherwise mark unknown. | Once per applicable step. |
| Closure probability mass | Sum over a precisely defined set of tokens that legally close the current container, checking their entire continuations. | Once per applicable step; event-set definition pending. |

The first three use only raw logits and emitted IDs. The last three join the
probabilities to parser/schema evaluation of candidate continuations. They are
analysis outputs, not additional raw model measurements. Never check only a
candidate token's first character, or equate absence of a detected schema violation
with proven existence of a valid completion. EOS and other special tokens require
explicit handling. The observer never feeds these checks back into generation.

## Revised comparison: constrained versus unconstrained JSON

The current pilot is ten existing eligible JSON tasks × two decoding modes, with
identical model/schema/prompts and full KV. Lua is excluded. This supersedes the
earlier no-mask scope for the constrained arm only: apply the schema mask to
output logits there; the unconstrained arm is unmasked. Use greedy decoding as
the proposed pilot control. Select tasks before observing comparative outcomes.
The three-hour target concerns collection after implementation and smoke testing.

Masks act after attention. Identical prefixes must yield matching raw logits and
attention within a predeclared numerical tolerance. Differences after token
sequence divergence describe different generated trajectories, not direct mask
changes to attention. Record raw excluded probability mass, raw top-choice
exclusion, and independent final validity. Shadow masks are valid only while the
unconstrained prefix remains viable. Preserve cutoffs and invalid runs.

### Planned analysis and interpretation

1. Identical-prefix control: compare raw logits and attention across modes;
   investigate mismatches before interpreting trajectory effects.
2. Intervention: excluded probability mass and forbidden-top-choice fraction by
   parser state, required-field count, and branch count, with eligible counts.
3. Structural attention: paired per-task differences in live/completed-production
   allocation, matching role, production type, depth, distance, and context length;
   report both group mass and position counts, plus matching coverage.
4. Completion: predefined before/after windows around multi-step production
   completion, excluding the event step from the primary contrast; include
   still-live controls and contribution counts at each offset.
5. Distance: fixed distance-bin attention distributions at matched parser states,
   separating prompt and self-attention and accounting for bin opportunity counts.
6. Outcomes: paired independent compliance, cutoff, length, and intervention
   summaries; show all ten tasks, not only successes.

Use task/template-level uncertainty, not token observations as independent
replicates. Freeze primary endpoints and a smallest meaningful effect before the
held-out evaluation. Assess sensitivity using pilot variability. Distinguish a
detected effect, an interval wholly inside a prespecified equivalence region,
and an inconclusive interval. A nonsignificant test is not proof of no signal.
Correct layer/head testing families, mark exploratory selection, and report
leave-one-task-out robustness. Exact paired sign-flip inference requires its
exchangeability assumptions; ten pairs provide 1,024 possible sign assignments.

The website at `sites/json-attention-study/` is an analysis protocol and local
summary-import viewer. It does not implement model collection or statistical
inference and contains no measured study results. Full traces for all twenty
runs are preferred only if smoke-test storage/runtime measurements permit them.

## Current priority: within-task parser-to-model analysis

User steering supersedes the paired constrained-decoding priority above:
constrained decoding is deferred. First inspect each existing JSON task with the
original conformance-viewer layout: task sidebar, step scrub/playback, generated
prefix, CFG productions, and schema state. No new model collection is authorized
by the viewer work alone.

The current viewer provides six linked descriptive graphs, all aligned to the
consumed-prefix step convention and selected layer/query head:

- Step -> live/completed production attention mass, with group sizes available.
- Current depth -> attention-weighted retrieval distance.
- Current depth -> base next-token entropy.
- Outstanding required fields -> valid closing-continuation probability, only
  where closure is syntactically eligible and the semantic check is exact.
- Branch candidate count -> base entropy, preserving branch-group identity.
- Selected earlier token -> attention over subsequent steps, marking its local
  production completion when measured.

Graph clicks select a step; token clicks select a key position. These graphs are
descriptive; they do not test independent observations at each token. Confirmatory
analysis remains completion contrasts with matched controls and held-out
future-attention prediction, plus controlled schema/probability comparisons.
Control distance, sequence length, lexical role and parse state; report event
counts, task-level uncertainty, and corrected layer/head tests. Exact numeric
windows are pilot proposals until frozen. Existing historical traces without
these measurements must display missing data, never synthesized model signals.

## Five-condition paired pilot (2026-10-20)

Latest requested scope: five intentionally selected JSON task conditions, each
run unconstrained and with audited XGrammar masking (ten measured generations).
Unconstrained collection remains priority one. Target GPU wall time is 2–3 hours,
with an absolute limit of 3 h 15 min, including loading, smoke checks, and
finalization; local analysis and implementation are outside that allocation.
The earlier within-task-first analysis remains primary; the paired comparison is
an additional collection arm, not a substitute for parser-to-model measurements.

Source inventory inspected:
`experiments/results/20261020T034017Z__schema_json_study/core/Qwen3-4B.cohort.json`.

| Condition | Existing source | Intentional selection / adaptation | Feature coverage |
|---|---|---|---|
| Locks | JSONSchemaBench-o43295 | Request three locks with id, path, locked_at and owner.name plus a cursor. Keep native schema; prompt requests useful nonempty structure. | Object/array transitions, optional versus required fields, varied local production completion. |
| Connections-short | JSONSchemaBench-o63999-array | Replace the previous 50-record wrapper cardinality with 4; retain record schema unchanged. | Repeated required-field countdown, strings/numbers, repeated comparable productions. |
| Connections-long | JSONSchemaBench-o63999-array | Same record schema and prompt structure as short, with 12 records. | Length/distance control at the same structural depth; repeated examples without changing schema family. |
| Nested-person | JSONSchemaBench-o69520-array | Replace the previous 185-record wrapper cardinality with 8; retain record schema unchanged. | Nested required obligations, inner versus outer completion, array/object depth. |
| Radio-config | SchemaBench-escape-447-array | Replace the previous 6-record wrapper cardinality with 1; retain record schema unchanged. Inspect original instruction text when freezing prompt. | Several explicit anyOf constant branches, nested objects, booleans, bounds and required-field changes. |

These are five conditions from four source schemas. The two connection conditions
are a deliberate within-schema length comparison, not independent schema samples.
Changed array sizes are benchmark-derived adaptations, never native benchmark
scores. Do not silently drop constraints. Format annotations in Radio-config must
have one explicit policy shared by both modes and the independent validator.
No regex-dependent schema is selected. Enum validation is needed for these
schemas, but general enum-progress feature extraction is not required.

Freeze identical prompt/schema/token budgets within each A/B pair, model
Qwen3-4B revision, greedy decoding, full KV, and identical capture/backend settings.
Candidate output cap: 2048 tokens, to be validated against witnesses and the smoke
run; any precollection revision applies equally to both modes. Preserve cutoffs.
Capture every layer/head and final raw logits, with effective precision recorded.

Use XGrammar only after auditing these exact schemas and their bounds, refs,
branches, and format policy. Document any fixed property-order restriction and
validate outputs independently. The comparison is XGrammar's audited generated
language versus unmasked generation, not an assertion of unrestricted schema
language equivalence. Do not apply a shadow mask to an irreversibly rejected
unconstrained prefix as if it were a valid state.

Budget policy: initial load and short/max-shape instrumentation smoke tests;
collect all five unconstrained runs first; then run constrained partners in the
same predeclared task order. Forecast from measured compute, transfer and write
costs. Plan collection to finish by 2 h 45 min and finalize by 3 h. Begin orderly
shutdown early enough to finish before 3 h 15 min. Do not start a request that
cannot plausibly fit its remaining request budget plus finalization reserve.
If ten runs do not fit, retain completed unconstrained data and mark missing
partners explicitly; never fill absent runs or change caps for one mode alone.

Confirm first-common-prefix attention/logit agreement across the two modes.
Store source hashes, exact adapted schemas/prompts, task-family IDs and adaptation
metadata before looking at results. No claim of a guaranteed runtime is made
until instrumented smoke throughput and artifact volume have been measured.
