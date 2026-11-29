# Design: compiler backend contract for hole-to-prompt lowering

Updated 2026-11-28. **Normative specification.** The sequential runner, current
runtime-hole renderer, mode switch and mass diagnostics are implemented and CPU
tested; this is not a claim that every abstract IR variant below has a new native
representation or that GPU performance has been validated. See
[execution instructions and boundaries](docs/sequential_execution.md).
Protocol: `sequential-holes-v1`.
This section supersedes fresh-call and repeated-reasoning prompt assembly. It does
not expand the supported schema subset. See [existing compiler design](docs/json_generation_design.md)
and [sequential conversation decision](docs/sequential_prompt_contract.md).

## 1. Boundary and invariant

The OCaml compiler lowers a supported schema into deterministic output operations
and typed decision sites. The runtime instantiates a site using earlier accepted
answers. The prompt backend renders that instantiated hole; it does not interpret
JSON Schema, solve constraints, infer dependencies, or invent semantic labels.

Let S be the schema, L the declared generation limits, and p the committed partial
instance. Define F(p) as the complete instances satisfying S and L that extend p.
For a hole h, D(h,p) is its admissible answer domain. Each accepted answer must have
a continuation in F(p). Within the supported subset and limits, the decision plan
must preserve every feasible semantic alternative, not select one witness merely
to simplify generation. Multiple plan routes may represent the same instance.
This is a compiler correctness obligation, not work assigned to the prompt renderer.

Feasibility is resolved AOT according to the existing design; runtime instantiation
selects precompiled domains/transitions using accepted answers and maintained state.
Exact domain objects may be symbolic (DFA, interval, collection plan); they need
not enumerate all values. A readable restriction summary is not the domain itself.

## 2. Typed hole IR

The following is algebraic pseudocode. Serialized variants must carry explicit
tags and be versioned; these are logical types, not an existing ABI.

```ocaml
type pointer = string              (* RFC 6901 instance pointer *)
type domain_id = string            (* exact compiled domain / mask descriptor *)
type continuation_id = string
type json = Json.t

type scalar_type = String | Integer | Number
type option_payload =
  | Emit of json
  | Enter of continuation_id       (* shape/branch decision, not a JSON value *)
  | Omit | Include

type option_entry = {
  index : int;                     (* contiguous 0 .. n-1 in this prompt *)
  label : string;                  (* derived deterministically; never invented *)
  payload : option_payload;        (* engine-only *)
}

type list_encoding = Json_values | Option_indices of option_entry list
type count_subject = Array_items | Additional_object_members
type kind =
  | Choice of option_entry list
  | Presence of option_entry list
  | Scalar of scalar_type
  | List of list_encoding
  | Count of count_subject
  | Key of { object_path : pointer }

type hole = {
  id : string;                     (* internal stable decision identifier *)
  target : pointer;                (* concrete path; array indices already bound *)
  description : string option;
  kind : kind;
  domain : domain_id;              (* includes all currently active constraints *)
  restrictions : restriction list; (* typed display projection, defined below *)
  relevant_facts : (pointer * json) list;
  continuation : continuation_id;
}
```

`restriction` is a tagged union: JSON type, inclusive/exclusive numeric bound,
exact decimal multiple, string length, regex with explicit search semantics,
supported format assertion, collection cardinality, item-domain description,
uniqueness, matching-item cardinality with predicate description, key-domain rule,
excluded value/key, or a named generation limit affecting this answer. Do not
permit an unstructured schema/plan dump as a substitute for these variants.
The compiler supplies logical descriptors; runtime binds state-dependent exclusions
and counts. Constraint order is fixed by this list, then compiler clause order.

Booleans lower to `Choice [false; true]` after feasibility filtering. Null is a
singleton. Finite scalar enums use `Choice`, not `Scalar`. Root target is the empty
pointer and is rendered as `the document root`. Dynamic-key questions target the
containing object; only after accepting the key is its escaped value path known.

## 3. Rendering and response codecs

Render exactly these sections, omitting absent/empty optional sections:

```text
Question: <stem below with target bound>
Description: <JSON-quoted original description, if supplied>
Options:
0: <label>
1: <label>
Restrictions: <deterministic rendering of applicable restrictions/facts>
Answer: <codec instruction below>
```

No internal IDs, whole committed document, repeated schema/task/reasoning, cache
settings or engine explanations appear in a hole message. A relevant derived fact
is rendered inside Restrictions as `Established <path> = <JSON value>` only if the
next question needs it and it is not already conveyed by prior answers. Semantic
context remains available through the conversation, not schema-dependency pruning.

| Variant | Exact question stem | Answer codec instruction | Accepted response meaning |
|---|---|---|---|
| Choice | Select one option for `{target}`. | One JSON integer option index. | Dispatch the corresponding payload. |
| Presence | Should `{target}` be included? | One JSON integer option index. | Dispatch Omit/Include; this is not a null value. |
| Scalar String | Provide the value for `{target}`. | Exactly one JSON string. | Decode and commit the string. |
| Scalar Integer | Provide the value for `{target}`. | Exactly one JSON number with an integer value. | Commit its exact numeric value. |
| Scalar Number | Provide the value for `{target}`. | Exactly one JSON number. | Commit its exact numeric value. |
| List Json_values | Provide the list for `{target}`. | Exactly one JSON array of values. | Validate/commit the entire list. |
| List Option_indices | Provide the list for `{target}`. | Exactly one JSON array of option indices. | Map indices to values before collection validation/commit. |
| Count Array_items | How many items should `{target}` contain? | One nonnegative JSON integer count, not an option index. | Fix length; instantiate item sites at indices 0 through n-1. |
| Count Additional_object_members | How many additional properties should `{target}` contain? | One nonnegative JSON integer count, not an option index. | Fix number of remaining dynamic members; exclude fixed members from this count. |
| Key | Provide the next property name for `{target}`. | Exactly one JSON string containing the property name. | Bind key, select compiled value domain, then visit its value site. |

Index/count wire encodings use integer literals. Scalar Integer follows JSON Schema
mathematical integer semantics rather than an accidental lexical restriction.
Whitespace around one answer is allowed; prose, Markdown fences and extra values
are not. Full answer completion requires a valid value plus the backend's end-of-
answer event; EOS is not literal text the model should print. Reaching a token or
context limit is not successful completion merely because the prefix parses.

Option labels for `Emit` include the exact JSON value; branch labels include supplied
title/description and a deterministic structural discriminator (e.g., tag constant
and required fields). Never invent business descriptions or display indistinguishable
generic labels when branches differ. Preserve discriminating constraints even if a
shallow summary would omit them. Indices use stable compiler order, filtered and
renumbered for this hole. Keep the exact index-to-payload mapping in the trace.
Presence ordering is Omit then Include when both are admissible.

## 4. Schema/plan to hole lowering rules

Apply these rules after normalization and feasibility analysis, not by matching
raw keywords in isolation. An empty domain is a compile-time unsatisfiable result
when known AOT, or an internal invariant failure if unexpectedly reached at runtime.
A singleton semantic answer is an engine operation, not a model call.

| Input to lowering | Output |
|---|---|
| `const` / singleton enum / forced null | Emit the value, no hole. |
| Non-singleton finite value domain | Choice with exact value payloads. |
| Optional property with both presence states feasible | Presence; if Include is selected, lower its value separately. |
| Required or forced-present property | Emit key; lower value. Required does not imply a known value. |
| Forced-absent property | Omit, no hole. |
| Non-finite scalar domain | Scalar with normalized effective restrictions and exact domain handle. |
| Fixed-property object | Deterministic delimiters/keys; traverse unresolved field decisions. No arbitrary-object answer hole. |
| Simple array supported as one locally enforced hole | List; finite item menus use Option_indices, otherwise Json_values. |
| Rich array / tuple (`prefixItems`) | Count if unresolved, then lower each position using its effective positional schema. Fixed length needs no count question. |
| Dynamic object members | Count (or a future explicit continuation protocol), then Key and value decisions. Key domain excludes existing names and includes property-name/pattern rules. |
| Supported semantic shape/type alternative | Choice with Enter payloads; then traverse selected continuation. |
| Supported static reference | Resolve plan site; instantiate target path. No reference-syntax prompt. |
| Supported bounded recursion | Use the same rules at each reached site with remaining-limit domain. No recursion-specific prose. |

For arrays, choose the List route only when the backend can enforce the complete
collection domain in that response, including supported matching and uniqueness
requirements. Otherwise use the structured plan or reject unsupported lowering;
never drop constraints to fit a template. A declared enum containing complex JSON
values can still use an indexed Choice: the engine emits the selected exact value.
Zero-length arrays/objects are deterministic when forced.

## 5. Constraint composition is domain construction, not extra questioning

| Feature | Backend contract |
|---|---|
| `type`, lengths, numeric bounds, `multipleOf` | Effective typed restrictions; preserve exclusive endpoints and exact decimals. |
| Supported `pattern` | Display exact regex with search semantics; compiled regular-language machinery enforces it. Do not silently anchor it. |
| `format` | Restrict only formats asserted by the accepted compiler policy; annotations are not enforced assertions. |
| `title`, `description`, `default`, `examples` | Titles/descriptions may explain a parameter. Defaults/examples do not force a value. |
| `allOf` | Conjoin domains; never offer conjuncts as options. Existing composition restrictions still apply. |
| `anyOf` | A route must satisfy at least one branch plus surrounding constraints. Do not incorrectly exclude values that match multiple branches. |
| `oneOf` | Route domain must satisfy exactly one branch plus surrounding constraints; selecting a branch alone is not an exclusivity proof. |
| `if`/`then`/`else`, dependencies, exclusions | Schedule semantic decisions, evaluate predicates deterministically, activate compiled domains and forced outputs. Do not ask the model to evaluate schema rules. |
| `uniqueItems` | Restrict supported list/item domains using JSON-value equality; index uniqueness is sufficient only when mapped values are distinct. |
| `contains`, `minContains`, `maxContains` | Use compiled matching predicates and feasible remaining counts; display the matching requirement, enforce it in the domain. |
| Fixed/pattern/additional/unevaluated key rules | Derive exact permitted names and value domains under the accepted subset; reject unsupported overlaps. |

## 6. Conversation, execution and failure contract

1. Supply task/source and optional complete reference schema once. Explain: the
   engine constructs JSON; the schema is reference; answer only the current hole.
   Append the first question to this context message. Do not ask for a separate
   initial whole-document answer or mandatory initial reasoning pass.
2. Runtime executes deterministic operations until a hole is reached. Binding and
   rendering must be pure with respect to the model: no LLM-generated questions.
3. Submit the question with a local mask for its exact response domain. Preserve
   previous questions/answers in the conversation and reuse its token/KV prefix.
   Cache misses affect cost, not logical history. Do not duplicate past reasoning.
4. Parse one final response, decode option mappings, check its domain membership,
   and commit atomically. The JSON output and model conversation are separate:
   assistant answer `1` can mean JSON value `"air"`.
5. Advance only through the mapped continuation. Any deterministic fact needed by
   a later semantic decision is conveyed briefly in that next question. Schedule
   by dependencies, with compiler source order as a stable tie-breaker.
6. Emit a complete document only after successful completion. Never expose partial
   JSON as a successful result. No automatic repair/retry in this protocol.

Errors are classified separately: unsupported compilation, unsatisfiable schema
within limits, malformed/out-of-domain response, context exhaustion, answer-budget
exhaustion, backend failure, and engine invariant failure. Existing concrete error
codes must be mapped explicitly when integrating this version. A future model
abstention signal needs a separate codec; do not accept arbitrary failure prose in
the value channel. Validity does not certify factual correctness.

Grouped multi-field questions and explicit evidence-check questions are not baseline
variants here. Earlier experimental templates remain archived interfaces; adding
either requires its own typed response domain and lowering rules.

## 7. Worked lowering trace

Given a required `method` enum `["ground","air"]`, a required `recipient` string
of minimum length 1, and a conditional that forces `insulated: true` when method
is air, the relevant instantiated holes and effects are:

```text
Choice /method
  options = [0 -> Emit "ground"; 1 -> Emit "air"]
  → Question: Select one option for /method.
    Options:
    0: "ground"
    1: "air"
    Answer: One JSON integer option index.
  ← 1
  → commit method="air"; activate conditional; emit insulated=true

Scalar String /recipient
  domain = strings of length >= 1 within declared generation limits
  description = "Recipient's full name"
  → Question: Provide the value for /recipient.
    Description: "Recipient's full name"
    Restrictions: JSON string; at least 1 character.
    Answer: Exactly one JSON string.
  ← "Ada Chen"
  → commit recipient="Ada Chen"
```

If a task asks for a list of tags from `["fragile","gift","urgent"]` with
`minItems:1`, `maxItems:3`, `uniqueItems:true`, lower to List Option_indices with
those three mappings and restrictions `1–3 distinct indices`. `[0,2]` maps to
`["fragile","urgent"]`. An arbitrary list of records instead uses Count then
per-record field holes; this avoids delegating rich document construction to the model.

## 8. Required integration checks

- Golden prompt/codec tests for every variant, absent descriptions, escaped keys,
  root paths, arrays, zero/singleton domains, and stable option mappings.
- A conditional trace verifies earlier answers change subsequent holes/domains and
  deterministic fields generate no model request.
- Sequence tests verify prior answers occur once in history; context/schema and
  reasoning are not manually reinserted. Record actual serving prefix-cache hits.
- Constraint tests verify display projection cannot weaken the exact enforced
  domain, including oneOf exclusivity and mapped-list equality.
- Preserve protocol version, hole descriptors, exact messages, responses, mappings,
  token counts and finish reasons in traces. Compare this protocol in a new cohort;
  do not relabel earlier fresh-call measurements.

## 9. Accepted experiment: three masking modes

Accepted 2026-11-28; instrumentation implemented, GPU measurements pending. Run the sequential
conversation protocol above in three modes with identical prompts, reference
schema policy, model/tokenizer, sampling settings, task selection and generation
limits. Keep this cohort separate from earlier fresh-call studies.

| Mode | Active token mask |
|---|---|
| Unmasked | No schema/JSON mask; use the same backend end-of-answer handling. |
| Syntax/type | Enforce the hole's response codec and basic types, including item types for simple lists; omit value-domain restrictions. An index/count is an integer with its codec's lexical syntax, but schema-derived ranges are not enforced. |
| Full hole constraints | Enforce the exact currently admissible hole domain, including index membership, scalar restrictions and supported collection constraints. |

All three use the same compiler plan and final validation. The masks apply to
model answers, not whole-document schema decoding. Syntax/type is not a weaker
compiler: the engine must reject an inadmissible answer in either weaker mode,
without repairing, retrying, choosing a default, or advancing an invalid state.
Report that failure separately from compilation rejection and budget exhaustion.
Keep descriptions and restrictions in all prompts; only the mask changes.

At step t, compute p_t by softmax of logits after the common temperature/logit
processing but before schema masks and top-k/top-p filtering. For allowed token
set A_t, record r_t = 1 - sum(p_t[v] for v in A_t). The requested primary diagnostic
is sum_t r_t. Also record generated-step count, mean/max r_t, and whether the
pre-mask argmax was blocked. A zero-temperature run uses raw-logit softmax for this
diagnostic and labels that convention explicitly. Include terminal-token steps;
do not count prefill tokens as sampled steps. For unmasked decoding, active-mask
removed mass is zero. Record nonzero losses from any separate sampling filters
separately, not as schema-mask losses.

Two complementary comparisons:

1. End-to-end: each mode follows its own accepted answers. Measure completion,
   independent schema validity, task quality where available, token counts, timing
   and failure category. Conversation histories can diverge; do not call their
   token-by-token differences a controlled same-prefix comparison.
2. Same-prefix diagnostic: along full-mask trajectories, compute both syntax/type
   and full-domain allowed sets on the same logits without additional model calls.
   Report the additional mass removed by full constraints. Full-domain tokens must
   be a subset of syntax/type tokens under the same declared codec/limits; test this
   invariant. Replay only valid prefixes, not invalid continuations from weaker modes.

The summed mass is a length-dependent diagnostic, not the probability that the
document is invalid. Preserve per-hole/per-step traces to distinguish syntax,
content, choice and termination conflicts. Instrumentation overhead is measured
separately from production timing. Never force the minimum legal length merely to
improve completion or make a masking mode appear faster.

## 10. Schema-level bounded completion (current contract)

Superseding decision, 2026-11-28. **Implemented in the strict standalone path;
local adversarial integration tests exercise the contract. Formal verification
and GPU validation remain separate work.** This replaces the earlier proposal for a universal
conversation-context certificate and a shared document-answer-token budget.

For a schema accepted under declared generation limits, every trajectory allowed
by full masking must finish a schema-conforming document after finitely many
model tokens and hole calls, provided the backend continues serving requests and
does not exhaust its context or operational resources. Schema-induced dead ends
and unbounded construction are forbidden. Operational failures remain explicit
runtime errors. The guarantee does not establish factual/semantic accuracy.

### Local and structural bounds, not an arbitrary global cutoff

- Bound each value hole using schema constraints and explicit internal generation
  limits where necessary. Never relax schema assertions to fit internal limits.
- Bound arrays, generated object members and recursive expansion. The compiler
  must establish finite structural execution on every allowed branch.
- Allocate each reached hole its own certified answer allowance. Do not let an
  early answer consume a shared answer-token pool needed by later holes.
- Do not impose an arbitrary hole-count cutoff. Derive a finite execution bound
  from the plan; many holes are acceptable when their construction is certified.
- Preserve feasible semantic alternatives within the declared generation domain.
  Reject uncertifiable constructions instead of silently selecting one witness.

Existing document-byte limits and aggregate answer-token budgets in the prototype
and frozen experiments are historical implementation/configuration behavior, not
proof that the new contract has been implemented. Migration must replace reliance
on a fixed whole-document cap with explicit local/structural limits and derived
costs; preserve earlier experimental configurations for reproducibility.

### AOT preparation

1. Schema compilation constructs bounded feasible domains and continuations,
   including supported capacity/cost metadata for dependencies and collections.
   It must establish that no admitted semantic choice creates a schema dead end.
2. Tokenizer linking prepares every reachable mask domain and completion table
   before the first generated token, including quotes, escapes and EOS. A byte
   witness alone is insufficient when no permitted token sequence reaches it.
3. Check artifact/backend compatibility. Do not require a worst-case full-history
   context reservation. Check actual context capacity at runtime before each call;
   exhaustion is an operational error, not a compiler satisfiability conclusion.

Certificates are tied to schema, effective limits, tokenizer and applicable
backend conventions. Incompatible settings require relinking/rejection, not
continuing under an invalid guarantee. Modes 0/1 are experimental controls outside
this guarantee; strict mode has no semantic-abstention branch.

### Hole-level invariant

Let d(q,b) be the minimum tokens, including EOS, needed to complete a hole from
state q using at most b remaining wire bytes. For a non-EOS token v of byte length
c leading to q', allow it only if c <= b and 1 + d(q',b-c) <= remaining hole tokens.
EOS is allowed only in an accepting state. Every step decreases the finite token
allowance; every allowed step retains a completion. Supported exclusion state
must participate in this argument rather than merely detecting duplicates later.

Example: pattern `^a*b$` with a four-character cap. After value prefix `aaa`, another
`a` is forbidden because the required `b` would no longer fit. Closing quote/EOS
are included in actual wire/token calculations. Pattern `^a{100}$` under an effective
32-character cap is rejected before generation as `NO_INSTANCE_WITHIN_LIMITS`.

### Plan-level invariant

Every admitted branch must have a feasible continuation; collection choices must
preserve remaining matching/unique capacity; recursion and structural expansion
must be bounded. Finite structural execution plus completion of each hole yields
finite total generation. The resulting total bound is derived, not a user-visible
shared token countdown. Runtime uses certified transitions, counters and admitted
state updates, not general search or a SAT solver.

### Failure classification

| Situation | Classification |
|---|---|
| No value satisfies schema within declared construction limits | `NO_INSTANCE_WITHIN_LIMITS` or established `UNSATISFIABLE_SCHEMA`, as appropriate |
| Analysis cannot certify the supported completion contract | `COMPLETION_UNCERTIFIED`; not evidence of unsatisfiability |
| Empty mask, impossible remaining required field, or exhausted certified local allowance after admission | Implementation/certificate violation; not an expected model failure |
| Context window exhausted | `CONTEXT_LIMIT_EXCEEDED`, genuine runtime operational failure |
| GPU/backend failure, OOM, cancellation, external deadline | Explicit operational failure; partial output is never successful JSON |
| Runtime configuration incompatible with prepared artifact | Configuration/admission error; no silent weakening |

A functioning backend must provide usable next-token scores and complete each
step in finite time. We do not promise a wall-clock deadline independently of
hardware. Formal proof of the implementation remains future work.

### Required verification

Use an adversarial scripted model that always prefers to continue whenever legal.
Test forced suffix/EOS completion, multiple holes with independent allowances,
large finite hole counts, every branch, uniqueness capacity, matching requirements,
bounded recursion and tokenizer-unreachable domains. Exhaustively compare small
accepted languages to detect lost alternatives. Inject context/backend failures
and verify they remain distinct from schema/certificate violations. Context failures
must not be used to justify weakening the schema-completion invariant.

## 11. Token stitching and mandatory AOT mask preparation

Requested 2026-11-28. **Strict preparation uses a sealed registry; historical
experiment paths retain their old lazy preparation.** Every reachable mask domain and its tokenization/completion machinery
must be prepared and certified before the first generated token, including
syntax-only controls and domains on branches not eventually selected. An uncertain
domain is an admission rejection, not permission to compile it on the serving path.
Mode 0 has no grammar mask. Modes 1/2 must obey the same preparation boundary.

Token stitching means consuming the entire decoded byte spelling of a vocabulary
token across automaton transitions, including JSON quotes, escape fragments and
multiple lexical pieces. A token may cross character/grammar boundaries within a
hole. It may not emit the surrounding document or next conversation turn. The
engine owns those boundaries; JSON serialization of the completed value is separate
from preserving the actual generated token IDs in the model conversation.

Use the inverse image of the supported bounded wire language under the tokenizer's
exact token-byte map: retain every supported token path whose decoded bytes are
accepted and whose EOS-terminated completion fits the budgets. Do not build a trie
from only the tokenizer's preferred encoding of a few example strings. A vocabulary
trie can accelerate token-to-DFA linking without restricting tokenizations. Special
tokens, byte fallback, Unicode fragments and EOS require explicit backend handling.
This preserves the supported wire language, not necessarily every serialization
outside the engine's declared canonical/numeric representation policies.

AOT product state includes automaton state, bounded byte/token resources, and any
finite structural state needed for eligibility. Store sparse transitions,
completion tables and reusable bitsets or a compiled mask evaluator. Runtime may
select a state, read tables, apply bitset operations, decrement counters and update
admitted exclusion data structures. Runtime may not compile regexes/grammars,
scan the vocabulary to discover transitions, construct new automaton products,
or solve new completion-distance problems. The exact allowed bitset is naturally
state-dependent; AOT preparation does not mean one constant mask for a whole hole.

Unknown previous values create an important boundary: uniqueness/name exclusions
depend on actual model answers. Precompute an exact parameterized exclusion
mechanism with certified capacity/completion updates, or precompute all bounded
states when small. Enumerating every possible seen-value set can be exponential.
Reject strict admission if neither construction is available; do not quietly use
the existing runtime exclusion-table builder. This restriction may reduce current
coverage and must be measured rather than assumed harmless.

Implementation: `completion_certificate.py` derives finite construction bounds;
`aot_masks.py` inventories reachable domains, links their token transitions,
prepares syntax controls, and seals the native registry. The strict exclusion
path uses prepared distinct-suffix capacities plus excluded-value membership
updates. A missing domain is an invariant violation, never a lazy fallback.
`HoleMasks.domain` and the legacy exclusion implementation remain available only
to historical paths. Runtime sessions over prepared tables are allowed.
The standalone CLI defaults to strict preparation; frozen headroom configurations
are unchanged. See [execution instructions](docs/sequential_execution.md) for the
actual default policy, admission restrictions, and operational errors.

Probability alignment is separate from legal-token reachability. [Grammar-Aligned
Decoding (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/2bdc2267c3d7d01523e2e17ac0a754f3-Paper-Conference.pdf)
defines sampling from the model conditioned on grammaticality; ASAp estimates
future grammatical probability using repeated samples. We do not implement ASAp
or claim exact conditional sampling. Model-dependent future probabilities are not
obtained from schema-only AOT tables. Keep the mass diagnostic and semantic tests.

Related work to examine for the completion claim: [Stay Within Your Bounds
(2026)](https://arxiv.org/abs/2608.28229) describes offline bounded pushdown summaries
and online distance-guided pruning/beam search. Do not claim bounded grammar
completion alone as a novel contribution without comparison to this work.
