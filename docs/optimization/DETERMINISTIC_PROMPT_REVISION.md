# Deterministic local-question revision — 2026-12-06

Status: implemented as opt-in `deterministic-local-v1`; not GPU-evaluated.
Historical results and the default legacy bundle remain immutable. Use
`--template experiments/specs/prompt_optimization_tacc/deterministic_local_v1.json`
with the existing prompt evaluation runner, or load this bundle and pass it to
`generate_semantic(template_bundle=...)`. Local integration verifies unchanged
mask rejection of invalid answers and unchanged initial context. The typed
backend's existing AOT context-certificate limitation remains; this change does
not establish a new admission guarantee. Effective schema/execution constraints
are labeled together where the existing packet lacks separate provenance.

## Isolated variable

Change local question rendering only. Preserve initial instructions, original
task/source context, schema visibility mode, conversation history, resolved-choice
messages, question order, grouping, count-first arrays, option indices, response
wire formats, masks, and execution limits. Recalculate context admission for the
new rendered prompts before any production experiment; old certificates cannot
be reused. Do not claim semantic improvement before measurement.

## Common rendering contract

- Use an action-specific stem and the exact field path (`/` for the root).
- Include existing author descriptions; do not invent field meanings or units.
- Render the effective local constraints once. Intersect constraints rather than
  overwriting source constraints with execution constraints. Deduplicate identical
  predicates; retain all nonredundant active predicates. Distinguish execution
  allowances from schema assertions.
- Specialize the answer instruction to the actual response type. Do not repeat
  the scalar/array/null/missing protocol on every numeric question.
- Retain semantic option indices and all legal alternatives. A concise branch
  label must be backed by compiler metadata establishing its distinguishing
  controller predicate; do not infer a label by grabbing an arbitrary const.
- Do not expose unrelated downstream constraints when the current answer only
  chooses a controller. If several options share a controller predicate, include
  their distinguishing predicates; never collapse them into the same label.
- Do not use reference answers, task IDs, or source-specific hand-written stems
  in the renderer. Task examples below illustrate reusable rules.

## Trace-grounded before / proposed after

Before excerpts are abbreviated from the matched deterministic original60 raw
results in `20261201T201857Z__prompt_comparison_tacc_full`. After text is a proposal.

| Feature / decision | Actual example and before | Proposed local question |
|---|---|---|
| Optional scalar | M364 `/collection_gps/accuracy_m`: inclusion question; `number` restriction twice; a paragraph covering scalar and array sentinels | `Extract /collection_gps/accuracy_m from the source. Return a JSON number >= 0, or {"missing":true} if not supplied.` |
| Bounded required numeric value | M296 `/bark_integrity_score`: generic value stem and verbose numeric constraints | `Extract /bark_integrity_score from the source. Return a JSON integer from 0 through 10.` |
| Pattern-constrained identifier | M296 `/pit_batch`: generic value stem plus regex metadata | `Extract /pit_batch exactly as stated. Return a JSON string matching ^PB-[A-Z0-9]{5}$.` Keep the exact pattern; do not invent a plausible matching identifier. |
| String length | M364 `/odor_profile`: generic optional scalar/array contract, minimum length 5 | `Extract /odor_profile from the source. Return a JSON string of at least 5 characters, or {"missing":true} if not supplied.` Do not instruct padding or fabricate detail. |
| Enum | M296 `/wood_species`: generic alternative question | `Select /wood_species from the source.` Follow with the existing indexed literal options and `Return one option index.` |
| Conditional branch / exclusive alternatives | M296 root: complete object schema repeated in each alternative | `Select /turn_in_category from the source. 0: brisket; 1: chicken; 2: pulled_pork; 3: ribs. Return one option index.` Use proven controller-to-option metadata; runtime branch effects unchanged. |
| Presence of a complex value | M296 `/injection_solution`: generic alternative stem, object constraints, omit/include | `Does the source supply /injection_solution? 0: omit; 1: include. Return one option index.` Existing task inclusion policy remains in shared context. |
| Simple unique list | M272 `/complications`: two array restrictions, generic optional-value paragraph | `Extract all /complications supplied by the source. Return a JSON array of distinct strings, or {"missing":true} if not supplied. Execution allowance: at most 16 items.` Preserve explicit empty-array meaning from the existing shared protocol. |
| Complex collection count | T03 root: `What value ... for this field? Field:` with empty path, count instruction in Meaning | `How many records belong in / according to the source? Record fields: userId, score, role. Return a JSON integer from 0 through 16 (execution allowance).` Do not insert the correct count or change count-first planning in this experiment. |
| Unique object item | T09 `/cut_units/0`: entire record schema twice plus canonicalization instructions | `Extract record /cut_units/0 from the source.` Show one field table with types, requiredness, and active constraints, including retention_type and slopes. Retain existing compact-JSON, raw-Unicode, recursively sorted-key, distinct-value, and conflict-signal requirements. Do not omit optional fields from the presentation. |
| Dynamic dictionary | B159 `/metadata/annotations`: generic complete-mapping question plus long metadata | `Extract /metadata/annotations as a JSON object of string keys and string values. Include the supplied entries.` Preserve any author description, key restrictions, and unknown-key ambiguity; do not invent annotation names. |
| Open-object continuation | M296 `/injection_solution`: generic alternative question, repeated description, full object schema | `Are there additional requested fields for /injection_solution? Already handled: salt_pct, sugar_g_per_l. 0: finish object; 1: add field. Return one option index.` Keep both choices; removing this decision is outside this ablation. |

## Features that do not imply new prompt kinds

`$ref` resolution supplies local metadata; it should not ask the model to follow a
definition. `allOf` contributes effective constraints, not a request to solve the
conjunction. `anyOf`/`oneOf` use exact compiler-provided alternatives where a choice
is actually needed; overlapping alternatives must not be mislabeled as exclusive
semantic categories. `required`, dependencies, exclusions, and closed-object rules
remain runtime obligations; expose their relevant effects only for the current
answer. `contains`/matching quotas and uniqueness contribute local eligibility or
exclusion restrictions when relevant; do not ask the model to reconstruct the
global plan. No claim that a specific matching-quota example was inspected here.

## Next direction, explicitly deferred

The user proposes using a model offline to interpret the schema, generate field
descriptions, and suggest semantic dependencies or useful extraction groups.
Store these as provenance-bearing, versioned annotations, freeze them before
evaluation, and keep runtime prompt rendering deterministic given that artifact.
No training is required to try this. Learned dependency suggestions are advisory:
they must not override compiler constraints or certify semantic independence.
Study this after deterministic prompt rendering, not simultaneously. Independent
requests, changed context selection, reordering, and regrouping are also deferred.

## Checks before model evaluation

Snapshot render real saved decisions across every prompt kind. Check duplicate
constraint elimination, correct active numeric bounds, stable option mappings,
presence/empty/null distinctions, and unchanged response grammars. Review the
before/after text with the user. Compare deterministic rendering on repeated
inputs. Run local context admission and existing mask/answer integration tests.
No new GPU session or accuracy claim is authorized by this document alone.

## Authorized next phases — 2026-12-07

User requested CPU mask audit, isolated prompt changes, GPU diagnostic evaluation,
and subsequent runtime-assembled record/array experiments. GPU authorization must
be requested when ready. Do not conflate these phases or claim scalar collection
support before it exists.

CPU audit uses real saved Qwen vocabulary and exact saved domains for calendar,
M176,M086,M296,M219,T09. Correct values must remain reachable through both byte and
multi-byte token sequences. Equivalent wire spellings are probes, not silently
assumed supported. See experiments/analysis/local_mask_reachability_audit.py.

Four fixed rendering variants: v2-scalar restores explicit value-only framing;
v2-presence restores child-field names; v2-order aligns field-table order with
canonical object encoding; v2-combined applies all three. Source/history, masks,
order, answer wire formats unchanged. Fixed diagnostic12: calendar,M176,M086,M296,
T09,M219,M364,M267,B831,M076 plus successful controlsM140,M088. Each variant gets
all12tasks, one document per configuration, no document retries. Compare with saved
v1 and old control, retain all outcomes and source reviews separately. No baselines
rerun. Only after this screen select a candidate for full60 confirmation; do not
choose a separate winner per task. This is development, not held-out evaluation.

Subsequent collection phase: test optional next-item/stop decisions with runtime
array construction and scalar record fields. Must preserve minimum-item reserves,
maximum counts, equality/uniqueness feasibility, and every branch's bounded valid
completion. Initial nonunique arrays can be isolated; distinct records require
suffix-feasibility/exclusion support before production activation. No fallback to
post-hoc validation/retry, no dropping uniqueItems. These are separate runtime and
artifact changes, not prompt-template ablations.

## December 8 revision: v3 general templates

Authorized deterministic revisions retain source/history and legacy/v2 controls.
String-valued CHOICE menus (including proven distinct required-constant branch
labels) may answer with exact JSON strings; presence/control menus retain indices.
Prepare their finite literal inventory at tokenizer linking; filter to the active
menu without changing branch identity. Fall back to indices when no unambiguous
string-label mapping exists. No task IDs or answer references enter lowering.
Minimum-length strings request source-supported surrounding wording and prohibit
filler. Other stems clarify source inclusion, record association, complete lists,
and counts of records rather than mentions. Existing masks and schema constraints
remain mandatory. T09 scalar-record construction is a separate runtime change.
Validate CPU mapping/masks and frozen rendering before an ours-only Qwen3-8B
60-task run, reasoning off and greedy, no retries, with 12 diagnostic tasks first.
Preserve each result; continue the remaining48 only if pilot completions remain
schema-valid and the allocation has time. Sync raw artifacts to Mac before scoring.

## December 8: runtime-owned records even under uniqueness

User requirement: structured records must use individual field-value questions,
including unique record arrays. Canonical serialization is internal runtime work.
Compiler artifacts now retain the finite property-name inventory from canonical
record plans (including nested records, union branches and literal objects).
For each feasible array count, load-time preparation builds a constructor frontier
with that exact count. Scalar masks consult the full remaining array frontier:
field bytes must have a distinct, bounded continuation, not merely be locally
valid. Optional presence choices also retain only feasible continuations. Runtime
emits keys/punctuation and recursively traverses nested objects/arrays. Model
scalar tokens cannot contain surrounding object structure or cross field boundaries.
Distinct matching arrays use the same frontier with contains counts intact.
Canonical numeric/string spellings and key order remain internal; arbitrary
object output order is no longer requested from the model. Existing artifacts
without record metadata require recompilation; they must not silently revert to
whole-record holes. This change is separate from the running v3 prompt-only study.

## Baseline ordering comparison

Future matched comparisons include XGrammar any_order=False and True as separate
systems, both with jump-forward enabled and one compiler thread. Preserve both
outputs and timings. A per-task best-of-two validity result is an explicitly
labeled oracle upper bound; it is not a single deployed configuration. For latency,
report each configuration and optionally the minimum among successful runs,
retaining the selection rule and additional cost of running both. Do not combine
one configuration's semantic outcome with another configuration's timing.
