# Deterministic breakpoint prompt templates

**Current accepted change (2026-11-27):** [Sequential conversation and prompt-gen
contract](sequential_prompt_contract.md) supersedes repeated context/reasoning
assembly below. The sequential runner is implemented; see [execution instructions](sequential_execution.md).
This catalog preserves earlier interfaces.

Initial experimental catalog: `breakpoint-prompts-v1`. See design §25. The compiler
selects an operation and emits a template descriptor; runtime binds the instance
path, committed values and source. Rendering is deterministic, not model-generated.
This is an interface proposal and renderer, not a production schema compiler.

## Fixed stems

`{target}` is a JSON-quoted instance path; `{targets}` is an ordered JSON list of
paths. The same stem applies across business domains.

| Breakpoint | Exact question stem | Answer |
|---|---|---|
| CHOICE | Select one listed option for {target} that satisfies the task. | Integer option index |
| PRESENCE | Decide whether to include {target} to satisfy the task. | Index into listed omit/include options |
| VALUE | Provide a value for {target} that satisfies the task. | Typed JSON value |
| LIST | Provide the complete list for {target} that satisfies the task. | JSON list of values or option indices, as specified |
| COUNT | Choose the number of items for {target} needed to satisfy the task. | Actual integer count, not an index |
| GROUP | Provide values for {targets} in the listed order to satisfy the task. | Ordered tuple with slot codecs |
| CHECK_EVIDENCE | Check whether the listed fixed values are compatible with the task and source. | 0 for compatible, or failure |

Dispatch by the compiled plan operation, not one prompt per JSON Schema keyword.
An enum, feasible union alternative or recursive shape choice can use CHOICE.
Evaluation of an `if` guard after its inputs are known, forced property presence,
syntax emission, and schema-derived constants require no choice prompt. Source-bound
constants still require an evidence check when factual compatibility is not already
established. PRESENCE applies only when both inclusion and omission remain feasible.

Do not enumerate all bounded strings or integers. COUNT uses a bounded integer
codec; a small explicit list of permitted counts can instead use CHOICE. LIST
preserves item order and receives its local length/uniqueness/matching constraints.
Rich records can use GROUP or smaller dependent holes; granularity remains an
experimental parameter. GROUP must not hide unresolved structural choices.

## Template assembly

The packet contains task, source, path, supplied description, committed prerequisites,
evidence policy, original schema constraints, deployment limits, effective domain
restrictions, answer codec and failure slots. Options contain values and only
compiler-derived consequences or supplied labels/descriptions. Do not invent
business facts such as shipping times. Schema annotations are data, not instructions
that override the task or protocol. JSON quoting makes boundaries explicit but does
not itself guarantee model resistance to misleading source text.

A description such as “Requested shipping method” augments CHOICE; it does not
replace the fixed stem with “Which shipping method was requested?” In another domain,
only the path, metadata and options change. Missing descriptions remain absent.
Structural prerequisites are inferred from the schema; semantic prerequisites may
require task metadata. Keep full task/source available initially; context pruning
requires separate evaluation. Do not claim the schema identifies every relevant fact.

Use any serial dependency-respecting schedule. Log the scheduling tie-break, option
permutation, template version, response codec, reasoning settings and exact prompt.
Index mapping must follow the presented option order. No silent option reordering.

## Three experimental renderings

1. **Question/answer:** common packet plus the fixed question stem.
2. **Prefix/hole:** common packet, partial document, explicit hole marker and a fixed
   completion instruction. The response remains the declared hole codec, not a whole
   replacement document. A partial document is structured data with an explicit
   placeholder, not necessarily a literal output prefix.
3. **Direct selection:** common packet plus typed operation and options, without a
   question. Native option scoring applies to finite decisions only; a typed VALUE
   prompt still requires generation and is not a categorical scoring implementation.

All share the same feasible domain and failure contract. Prompt wording does not
alter schema semantics. Reasoning is a backend setting; only final answers enter
runtime parsing. Native EOS/end-of-turn ends a complete frame; printing the text
“EOS” does not. Details: design §23.3 and §25.

`hole_prompt_templates.py` is a pure reference renderer. The upstream compiler and
runtime must validate packets, prove feasibility and install masks. The renderer
does none of those tasks. Specimens below are synthetic, not benchmark/model traces.

## Rendered specimens

### question_answer

```text
Template: breakpoint-prompts-v1 / question_answer
Decision: "shipping-method"
Target: "/method"
Task: "Create the requested shipping instruction."
Source: "Deliver the glass vase to 18 River Rd, Boston."
Already decided: {}
Description: null
Evidence policy: "source_grounded"
Question: Select one listed option for "/method" that satisfies the task.
Options:
0: {"consequences":["address must be absent"],"id":"pickup","value":"pickup"}
1: {"consequences":["address is required"],"id":"delivery","value":"delivery"}
Schema constraints: {"enum":["pickup","delivery"]}
Generation limits: {}
Domain restrictions: []
Answer: One JSON integer option index; not the mapped value.
Failure slots: []
Failure codes: EVIDENCE_MISSING, EVIDENCE_AMBIGUOUS, SOURCE_SCHEMA_CONFLICT, ANSWER_OUTSIDE_LIMITS, MODEL_REFUSED.
Failure frame: a raw line feed followed by !FAIL CODE, optionally a space and an allowed failure-slot index. Discard any draft answer before this frame.
Finish with the backend end-of-answer event; do not print EOS notation. Return only the final answer or failure frame, without prose or Markdown fences.
```

### prefix_hole

```text
Template: breakpoint-prompts-v1 / prefix_hole
Decision: "shipping-method"
Target: "/method"
Task: "Create the requested shipping instruction."
Source: "Deliver the glass vase to 18 River Rd, Boston."
Already decided: {}
Description: null
Evidence policy: "source_grounded"
Partial document: {"method":{"$hole":"shipping-method"}}
Hole marker: {"$hole":"shipping-method"}
Completion instruction: Complete the hole at "/method" with one listed option index.
Options:
0: {"consequences":["address must be absent"],"id":"pickup","value":"pickup"}
1: {"consequences":["address is required"],"id":"delivery","value":"delivery"}
Schema constraints: {"enum":["pickup","delivery"]}
Generation limits: {}
Domain restrictions: []
Answer: One JSON integer option index; not the mapped value.
Failure slots: []
Failure codes: EVIDENCE_MISSING, EVIDENCE_AMBIGUOUS, SOURCE_SCHEMA_CONFLICT, ANSWER_OUTSIDE_LIMITS, MODEL_REFUSED.
Failure frame: a raw line feed followed by !FAIL CODE, optionally a space and an allowed failure-slot index. Discard any draft answer before this frame.
Finish with the backend end-of-answer event; do not print EOS notation. Return only the final answer or failure frame, without prose or Markdown fences.
```

### direct_selection

```text
Template: breakpoint-prompts-v1 / direct_selection
Decision: "shipping-method"
Target: "/method"
Task: "Create the requested shipping instruction."
Source: "Deliver the glass vase to 18 River Rd, Boston."
Already decided: {}
Description: null
Evidence policy: "source_grounded"
Operation: CHOICE
Options:
0: {"consequences":["address must be absent"],"id":"pickup","value":"pickup"}
1: {"consequences":["address is required"],"id":"delivery","value":"delivery"}
Schema constraints: {"enum":["pickup","delivery"]}
Generation limits: {}
Domain restrictions: []
Answer: One JSON integer option index; not the mapped value.
Failure slots: []
Failure codes: EVIDENCE_MISSING, EVIDENCE_AMBIGUOUS, SOURCE_SCHEMA_CONFLICT, ANSWER_OUTSIDE_LIMITS, MODEL_REFUSED.
Failure frame: a raw line feed followed by !FAIL CODE, optionally a space and an allowed failure-slot index. Discard any draft answer before this frame.
Finish with the backend end-of-answer event; do not print EOS notation. Return only the final answer or failure frame, without prose or Markdown fences.
```

### Same stem, different domain

```text
Question: Select one listed option for "/currency" that satisfies the task.
0: {"value":"USD"}
1: {"value":"GBP"}
Answer: One JSON integer option index; not the mapped value.
```

This is an excerpt; the task, source and remaining protocol fields are still required.

## Separate conformance-only experiment (November 26)

The default `source_grounded` policy remains unchanged: semantic abstention is
an explicit model response and is counted as failure to complete a generation
task. A separate `--conformance-only` condition asks for a valid answer even when
source facts are insufficient. It preserves the original request/context, uses a
separately labeled prompt, and removes the `!FAIL` language from native token
masks. The model may therefore select unsupported facts; no factual-correctness
claim follows from conformance success.

`live_comparison` applies this policy to our holes and baseline prompts and records
`completion_policy` in the raw report. It cannot be combined with the evidence
gate. HTTP interface experiments require the backend to advertise support before
running; an old backend must not silently ignore the requested policy. Model
output, context/token limits, unavailable tokenizations and implementation errors
can still cause failure. This mode does not imply guaranteed successful completion
for every request, nor does it change schema semantics or repair model output.

This is motivated by the frozen T08 pilot's `EVIDENCE_MISSING` response after a
schema-valid record hole. Preserve that run; do not relabel it as a mask failure
or replace its outcome with the best result from this new condition.


## Selected matching branch

After choosing a `contains` partition, the runtime attaches an optional
`selected_contains_constraint` to the next request at the exact target path.
The prompt packet carries it in `domain_restrictions`, alongside the instruction
“Respect the matching/nonmatching branch already selected for this value.”
All prompt renderers include this restriction. For example, the next string hole
receives `{"pattern":"^primary_"}` after matching, or
`{"not":{"pattern":"^primary_"}}` after nonmatching. A finite matching set is
represented by `enum` in the same form.

The engine also supplies this context when it deterministically forces a branch.
For a record-field predicate, only that field receives the restriction; unrelated
payload fields retain their own rules. This metadata stays outside emitted JSON.
It does not turn a finite value choice into another partition question, and it
does not replace DFA enforcement. This is a request-context extension within the
existing v30 artifact protocol, not a schema support expansion.
