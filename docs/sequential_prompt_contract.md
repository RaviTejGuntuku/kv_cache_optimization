# Sequential hole-filling prompt contract

Accepted direction: 2026-11-27. Runtime integration added 2026-11-28; see
[execution instructions and current boundaries](sequential_execution.md).
Learned-model GPU validation remains pending. This supersedes fresh-call
prompt assembly and repeated initial reasoning in the headroom replay, not the
schema support policy. Preserve prior experiments; use a new protocol identifier
for implementation and measurements of this contract.

## Conversation lifetime

One sequential conversation belongs to one document. Its initial message contains
the task/source and may include the complete schema as reference, once:

```text
You will answer a sequence of questions to help construct a JSON document.
The supplied JSON Schema is reference material. The engine constructs the
document and enforces its constraints. Do not generate the complete document.
Answer only the current question in the requested format.

Task/source context: <context>
Reference JSON Schema: <schema, when included>

Question: <first question>
Description: <if supplied>
Options or restrictions: <when applicable; includes answer encoding>
```

Append each accepted assistant answer and the next user question. Do not request
a standalone initial reasoning response. Reasoning remains a backend experimental
setting; never manually duplicate prior reasoning in subsequent user messages.
Reuse the conversation's KV prefix through the serving adapter. Full-history API
serialization is distinct from repeated content inside the history. Cache reuse
requires matching token prefixes; cache eviction must not change conversation
semantics. History still consumes context even when its KV is cached.

Later turns contain only the question, optional description, and options or
restrictions. Include a relevant engine-derived fact only when necessary to
interpret the question; do not repeat the entire committed document or task.
Persist exact messages, token counts, response codecs, masks, and protocol version
in experiment artifacts. Exceeding context remains an explicit failure; no silent
history truncation or automatic retry.

## Prompt generation is over decisions, not individual schema keywords

The compiler normalizes references and constraints, resolves supported feasibility,
and produces typed decisions. A deterministic renderer binds the target instance
path, original description, currently admissible domain, and response codec.
Arbitrary field names do not require bespoke generated prose. Descriptions are
data, not instructions that can override the protocol. Do not invent units,
business meanings, or explanations absent from the task/schema.

| Decision | Fixed question template | Options/restrictions and response |
|---|---|---|
| Finite choice: enum, boolean, feasible alternative | Select one option for `{target}`. | Stable indexed options with actual values or meaningful branch descriptions; answer one integer index. |
| Optional presence | Should `{target}` be included? | Admissible omit/include options, indexed. Omit this decision if presence is forced. |
| Scalar value | Provide the value for `{target}`. | JSON type and effective value restrictions; answer exactly that JSON value. |
| Simple list | Provide the list for `{target}`. | Item type/domain, length bounds and supported uniqueness/matching restrictions; answer one JSON array (or explicitly a list of option indices). |
| Structured collection count | How many items should `{target}` contain? | Feasible count domain; answer an actual integer count. Follow with decisions at indexed item paths. |
| Dynamic property name | Provide the next property name for `{target}`. | Allowed key domain and already-used exclusions; answer a JSON string. Presence/count policy determines whether another key is needed before this question. |
| Grouped values (optional interface) | Provide values for `{targets}` in the listed order. | Per-slot types/restrictions; answer an ordered JSON array. Not required for sequential MVP. |

Singleton choices, constants, required fixed keys, punctuation and forced presence
are emitted by the engine with no model question. A required field may still have
a semantic value hole. Rich objects are decomposed into decisions; avoid asking
the model to generate the entire object merely because its schema type is object.

## Constraint lowering

| Schema feature | Effect on the prompt / engine |
|---|---|
| `title`, `description` | Optional original parameter/option explanation. `default` and `examples` are not forced values. |
| `enum`, `const`, finite domain | Choice menu, or deterministic emission for a singleton. |
| `type`, string length, supported `pattern`/format assertions | Typed value restriction. Show the exact supported regex with JSON Schema search semantics (not implicit full-match); enforce through the hole machinery. |
| Numeric bounds and `multipleOf` | Exact bounds, exclusive endpoints and decimal step; no floating-point rounding in the domain. |
| `required`, dependencies, exclusions, conditionals | Schedule decisions and update admissible domains/presence. Do not ask the model to evaluate schema predicates or select an invalid branch. |
| Supported `anyOf`/`oneOf` | Semantic alternative menu only where the plan exposes a choice. Preserve distinct feasible meanings; selection must not discard other applicable constraints. |
| `allOf` | Conjoin supported constraints; never present conjuncts as alternatives. |
| `minItems`, `maxItems`, `uniqueItems`, `contains` bounds | List/count restrictions from the current feasible plan; retain enforcement in the engine. Do not pretend a sentence in the prompt guarantees them. |
| `properties`, key patterns, additional/unevaluated property policy | Fixed-key structure and/or name decisions over the compiled key domain. |
| Static references / supported bounded recursion | Resolve the appropriate plan and instance path; no question about reference syntax. |

Display runtime-effective restrictions, including branch-dependent ones and
declared generation limits that constrain the answer. Do not dump internal state,
byte-accounting machinery, cache settings, template IDs or full plan JSON into
model messages. A readable summary never replaces the exact enforced domain.

## Example: same templates, different fields

```text
Question: Select one option for /shipping/method.
Description: Requested shipping service.
Options: 0: "ground"; 1: "air". Answer one integer index.

Assistant: 1

Question: Provide the value for /recipient/name.
Description: Full name of the recipient.
Restrictions: JSON string; 1–100 characters. Answer only the JSON string.

Assistant: "Ada Chen"

Question: Provide the list for /recipient/emails.
Description: Contact email addresses supplied in the source.
Restrictions: JSON array of 1–3 distinct strings. Answer only the array.
```

Values above are illustrative, not benchmark evidence. An air-dependent constant
such as `insulated: true` is inserted by the engine, not requested as a hole.

## Implementation acceptance checks

- Initial context/schema appears once; later messages contain no copied task or
  reasoning transcript. Previous answers remain in the actual conversation.
- Template rendering is deterministic; option indices map to exact runtime values.
- Tests cover constant/no-call, optional presence, enum, scalar, list, conditional
  domain updates, and dynamic names; masks and final independent validation remain.
- Verify real serving-prefix reuse and compare cold versus reused prefill without
  claiming caching makes subsequent decoding instantaneous.
- Compare separately against the frozen fresh-call experiments; this is a protocol
  change, not a relabeling of existing measurements.
