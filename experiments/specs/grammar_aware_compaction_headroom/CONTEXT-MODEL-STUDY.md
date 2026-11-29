# Schema–JSON headroom study: model and KV retention

Updated October 19, 2026. Current specification for the first headroom study.
Supersedes the 30-task, four-GPU proposal. No new billed session is authorized by
this document. The parser-state/attention representation study is separate.

## Question and scope

How do model choice, retained KV capacity, and eviction policy affect the ability
to generate JSON conforming to a supplied JSON Schema? Measure model effects,
capacity effects, policy effects and their interactions on the same tasks.

This study uses JSONSchemaBench and SchemaBench only. StructEval and reasoning
questions are excluded. Semantic content fidelity in Escape Translation can be
reported as a secondary native metric; schema compliance alone does not prove it.

Syntax and schema failures share the parent category grammar violation, with
separate subtypes. This classification does not assert that every JSON Schema is
exactly representable by a CFG. Full JSON Schema validation is authoritative.

## Existing evidence and implementation status

The historical pilot used Qwen3-4B-Instruct-2507 on four JSONSchemaBench tasks:
34 actual generations and 10 reused unpressured controls. One task passed with
FULL/H2O but failed with random at 2K/4K; two already failed schema checks with
FULL; one hit the old 2,048-output-token cap in every condition. These observations
cannot establish model effects or benchmark-wide policy differences.

Implementation checkpoint: FIFO, deterministic H2O ties, P+B budgets, sequential
three-model phases, checksum-verified local exports, compiler-style diagnostics,
compressed traces and model-separated UI curves are implemented. Eighteen Python
checks and JavaScript aggregation checks passed locally. The frozen manifest is
in `schema-json-study/`; its README lists exact task IDs and adaptations.
Generic JSON syntax production spans remain distinct from retrospective schema
validation; this is not an exact incremental schema parser.

On October 19 (local time), H100 PCIe Community/Secure, H100 SXM Community and
H100 NVL Community creation all returned no available instances. An A100 SXM 80GB
Secure pod provisioned at $1.79/hour for the authorized pilot-first session.
The 30-minute pilot finished and passed the three-model GPU functionality gate:
18 nominal conditions, 12 distinct generations, six reused unpressured controls.
Seven long generations reached a wall-clock deadline and remain unscorable for
grammar compliance. The full 120-condition core completed under run ID
`20261020T034017Z__schema_json_study`. These pilot observations establish working
instrumentation, not reliable task-completion times or an accuracy conclusion.

Final verification: 82 distinct GPU generations plus 38 reused unpressured
controls, all raw checksums verified, no missing matrix cells. Nominal outcomes:
38 successes, 33 schema violations, five syntax violations, seven output-contract
failures, and 37 wall-clock interruptions. FIFO produced paired schema regressions;
the small adapted corpus and substantial censoring prevent a general ranking of
model versus context effects. Full results:
`experiments/results/20261020T034017Z__schema_json_study/core/analysis/RESULTS.md`.
The pod was confirmed stopped at delivery; approximately 6h 4m total GPU rental
costs $10.87 at the quoted rate, excluding storage and rounding.

Session update: the user chose **“Keep full grid!”** after the pilot showed that
five hours was insufficient. Preserve all 120 core conditions. The revised
planning allowance is approximately 7.3 compute hours before overhead, with a 10-hour total session
ceiling (about $17.90 GPU rental at $1.79/hour, excluding storage). The earlier
4–5-hour target below is superseded for this session. Keep the idle guard enabled,
sync and score locally, and stop immediately after core delivery; do not admit
the optional extension within this budget. Pilot deadlines are not EOS estimates.

## Matrix and resource budget

| Dimension | Setting |
|---|---|
| GPU | One H100 80GB, subject to session-specific approval and availability |
| Models | Qwen/Qwen3-4B, Qwen/Qwen3-8B, Qwen/Qwen3-14B, original releases |
| Decoding | BF16, greedy, enable_thinking=False, no constrained decoding |
| Core | Eight tasks on all three models and all five conditions |
| Extension | Four predetermined tasks, only if timing permits complete comparisons |
| Conditions per task/model | FULL; FIFO at P+512/P+2,048; H2O at P+512/P+2,048 |
| Random | Excluded from this bounded study |
| Runtime | Target 4–5 hours including setup, loading, timing gates and final sync |

Core: 8 × 3 × 5 = 120 conditions. Extended: 12 × 3 × 5 = 180.
FULL is evaluated once per task/model. A finite condition whose entire trajectory
fits its budget may reuse an exactly matched FULL result with explicit provenance;
reused controls have no independent policy timing or memory measurement.

| Mean seconds per generation | 120-condition compute time | 180-condition compute time |
|---:|---:|---:|
| 62 (historical 4B pilot) | 2.07 h | 3.10 h |
| 90 | 3.00 h | 4.50 h |
| 120 | 4.00 h | 6.00 h |

These are arithmetic estimates, not measured 8B/14B throughput. Reserve at least
45 minutes for setup/loading, pilot overhead and delivery. A five-hour session
leaves 4.25 compute hours: 120 conditions require <=127.5 seconds on average;
180 require <=85 seconds. Eight tasks are the core target, not a guarantee.

Load models sequentially; estimate total work across all models before admitting
extension tasks. Prioritize completing the core for all models over optional
coverage on the first model. Budget any reload needed for extension work. Report
partial blocks if the deadline intervenes. Do not silently reduce model coverage.

## Task selection and manifest

Exact IDs and model revisions are frozen in `schema-json-study/study.json` and
the per-model cohort files. The old 71-task cohort is not this manifest. Two native
short cases plus six adapted medium/long cases form the core. All medium/long
cases use fixed-cardinality arrays of source-schema records, not native benchmark
workloads. Complex Schema selection is limited to a downloaded 12-file candidate
subset of the first 50 public Drive listings; it is not uniform corpus sampling.

| Source and primary selection stratum | Core | Extended total |
|---|---:|---:|
| JSONSchemaBench: required fields, types, enums, forbidden properties | 2 | 3 |
| JSONSchemaBench: nesting, arrays, references, item counts | 2 | 3 |
| JSONSchemaBench: string patterns, conditional/combined schemas | 2 | 2 |
| SchemaBench: Complex Schema | 1 | 2 |
| SchemaBench: JSON-compatible Escape Translation | 1 | 2 |
| Total | 8 | 12 |

Assign each task one primary stratum, while retaining all its feature tags.
Core length mix: two short, three medium, three long. Extension adds two short,
one medium and one long, yielding four of each overall. Length bands, measured
with a pinned Qwen3-4B tokenizer on reference/witness outputs: short <=512,
medium 513–2,048, long >2,048 tokens. Record per-model token counts as well.
These are selection bands, never generation ceilings.

Selection procedure:
1. Pin releases/revisions, inspect actual inputs, and deterministically select
   within eligible strata (seed 0, stable source-ID ordering). Deduplicate across
   sources. Freeze a same-stratum replacement order for unusable cases.
2. Validate each schema against its declared draft, resolve references locally,
   and validate at least one witness. Exclude unsatisfiable/unresolved schemas.
   A valid witness proves satisfiability, not that all model outputs will be long.
3. Long tasks must require substantive arrays/records or other long content in
   their schema/task instructions. A long schema prompt or arbitrary long witness
   does not suffice. Do not pad prompts to force eviction.
4. If native cases cannot satisfy the length quotas, explicitly label controlled
   benchmark-derived extensions, preserve original and modified inputs, and report
   their results separately. No silent substitution with synthetic benchmark data.
5. Escape Translation cases must have a supplied formal JSON Schema. If absent,
   adding one creates an adapted task; record that adaptation. Check native
   content-preservation scoring separately from syntax/schema scoring.

Manifest fields: source/revision/task ID, native or adapted, complete prompt and
schema with hashes, draft/reference bundle, witness/reference and validation,
primary stratum/feature tags, length band, core/extension rank, source scorer,
model/tokenizer revisions, chat template and per-model P. Include all executable
settings and software versions in the run manifest. Selection is not based on
FULL success or observed eviction failures.

Sources:
- https://github.com/guidance-ai/jsonschemabench
- https://github.com/thunlp/SchemaReinforcementLearning

## Capacity semantics and policies

P includes the entire tokenized prompt and chat template for a given model.
C=P+B is the maximum retained KV entries per layer/KV head; B is 512 or 2,048.
The full prompt is initially retained. Eviction begins only when the cache exceeds
C. Original absolute RoPE positions continue increasing; C is not a total output
length limit or a sliding positional-index reset.

| Policy | Retention rule | State used |
|---|---|---|
| FULL | Keep every KV entry | No selection score |
| FIFO | Keep newest C entries | Positions/age only |
| H2O+recent | Protect newest R=floor(C/2); fill remaining C-R slots with highest-scoring older survivors | Positions and accumulated attention weights |

For H2O, per layer/KV head/position, sum attention weights across processed queries
and query heads sharing that KV head, during both prefill and decoding. No score
decay or age normalization. Remove scores when entries are deleted. Selection may
differ across layers/heads. Q and K determine the weights; V contents, parser state,
schema information and correctness labels are not used for ranking. Resolve exact
score ties by original position, preferring newer entries, for reproducibility.

FIFO versus H2O compares complete policies: it does not isolate attention scoring
from H2O's allocation of half the budget to older tokens. Without random+recent,
we must not claim to have isolated that mechanism.

Consume a token, update scores, then prune before the next forward pass. A transient
C+1 entries may exist. Initial output logits use full-prefill KV; removals cannot
change logits already computed. Record the forward pass first affected by each
eviction. Deleted entries never return; saved output is not replayed into the model.

Retain ALL generated tokens in artifacts. No fixed generation-token ceiling.
FULL remains subject to native positional and hardware limits. Session deadlines,
OOM and positional limits are interruptions, not grammar failures. The pilot must
verify FULL memory feasibility for selected prompts/output workloads. Report C,
B, retained bytes, auxiliary metadata, eviction onset and actual removed positions.
Equal C across models need not mean equal memory bytes or equivalent text coverage.

## Mutually exclusive primary outcomes

| Outcome | Definition |
|---|---|
| Success | Response is a complete JSON document satisfying the supplied schema |
| JSON syntax violation | Model finishes, but the response cannot be parsed as JSON |
| Schema violation | JSON parses but fails declared-draft schema validation |
| Output-format violation | Extraneous prose/fences surround an otherwise identifiable JSON document |
| Interrupted/unscorable | Deadline, position limit, OOM, infrastructure or validator failure prevents a completed trustworthy score |

Scoring precedence: interruption first; then recognizable extraneous wrapper;
then syntax; then schema; otherwise success. Accept surrounding JSON whitespace.
Wrapper detection must be conservative and source-preserving: accept a single
fenced payload or an unambiguous complete JSON span with extra text, not arbitrary
brace extraction from a malformed response. Preserve secondary diagnostics for
any extracted payload; never silently repair it to turn a failure into success.

An unclosed object at model EOS is a syntax violation. The same prefix at our
wall-clock deadline is interrupted. Empty output at EOS is a syntax violation.
Reject non-JSON constants such as NaN and Infinity. Keep existing last-key-wins
JSON object semantics for duplicate keys; retain all source occurrences and attach
schema errors to the effective last value. A separate duplicate-key warning is
not a JSON syntax failure. Record this policy in the manifest.

Schema subtypes (record all applicable errors): required, type, enum/const,
additionalProperties, pattern/string length, numeric bounds, array bounds or
uniqueItems, and conditional/combinator failures. Subtypes may overlap; their
counts do not sum to the number of failed tasks. Retain validator keyword, message,
instance JSON Pointer and schema JSON Pointer, including nested branch errors.
Group combinator child errors beneath their parent instead of presenting every
rejected alternative as an independent violation.

Use the declared draft and pinned validator. Format annotations remain off unless
explicitly required by a selected benchmark; flag and separately report such cases.
Final schema validity is authoritative, not approximate EBNF membership. Secondary
Escape Translation fidelity errors do not change the primary schema outcome.

## Compiler-style error localization and UI

Every diagnostic must identify the most precise justified source location in the
unaltered response and the corresponding schema rule. Use a source-preserving
JSON lexer/parser to map instance paths to key/value/container spans; a parsed
Python dictionary alone loses the locations we need.

Store half-open UTF-8 byte spans as canonical offsets, plus derived line/column
(1-based Unicode code points), browser UTF-16 offsets, overlapping generated-token
indices and emission steps. Maintain a mapping for payload extraction and Unicode
escapes. Account for tokenizer decoding across token boundaries; never assume
one model token equals one character or JSON terminal.

| Error | Primary highlight | Related location |
|---|---|---|
| Invalid JSON character/escape | Invalid character/escape span | Expected terminal or lexical rule |
| Missing delimiter / unexpected EOF | Zero-width insertion marker at detection point/EOF | Unmatched opener or relevant preceding construct |
| Wrong type, enum or numeric value | Entire offending value | Schema keyword and permitted value/type/bound |
| Forbidden property | Property-name span | additionalProperties rule; optionally whole member |
| Missing required property | Insertion marker at the completed object's closing brace | Object span and missing name in schema's required list |
| Pattern or string length | Entire string value | Pattern/length rule; smaller substring only when demonstrably justified |
| Array length | Array span, with closing-bracket marker | minItems/maxItems rule |
| Duplicate array item | Later equal item | Earlier equal item and uniqueItems rule |
| oneOf/anyOf/conditional | Applicable instance/container span | Parent schema rule and grouped branch diagnostics |
| Prose or fences | Extraneous text span | Output contract |

Some violations have no unique bad token. Do not invent one: missing fields use
insertion markers; relational/aggregate constraints use related spans. A parser's
first detection point need not be the causal source of an error.

Each diagnostic records: category/subtype, source and schema spans/pointers,
message, expected/actual, related locations, detection stage, emission step of the
highlight, and earliest proven invalid prefix if known. Unknown remains null.
Final validator errors are retrospective: never claim they were known at an earlier
decode step merely because their highlighted token was already emitted. Distinguish
an incomplete but viable prefix from a definite violation. Do not infer a causal
eviction event from timing proximity alone.

UI requirements:
- Task/model/capacity/policy selection; full input and schema; untouched output.
- Clickable diagnostics jump to highlighted source AND schema rule, with line,
  column, explanation and related spans; compiler-style markers for absent text.
- Decode-step controls and autoplay beside the output; display step-local parser
  status separately from explicitly labeled final/retrospective diagnostics.
- Retain grammar-production annotations with coverage limitations; show eviction
  events by layer/head, original token positions/text and first affected forward.
- Outcome curves versus capacity, split by model and policy, with sample counts,
  interruptions and actual eviction exposure visible.

## Analysis and interpretation

Report syntax violations and schema violations separately, plus their aggregate
(grammar violations); do not add the aggregate to its subtypes. Show format errors
and interruptions separately. Report compliance among completed scorable responses
and completion fraction over all scheduled conditions. Show pending/unrun cells.

Use paired FULL-to-finite transitions, paired FIFO/H2O differences, baseline model
differences and model-by-retention interactions. Report task-level results, sources,
length bands, native/adapted cohorts and a clearly defined equal-task macro-average.
Use paired task-level bootstrap intervals; repeated cells and reused controls are
not independent tasks. Eight to twelve tasks provide exploratory evidence about
large effects, not precise population estimates or per-task failure probabilities.

Always show eviction exposure. Short outputs may complete before any eviction;
they inform baseline model compliance but cannot demonstrate eviction robustness.
Model family is held to Qwen; do not generalize these three checkpoints to all LLMs.

## Implementation gates and scheduling

Local implementation and the frozen manifest are ready for the GPU pilot. The
following gates govern execution; local gates 1–3 have initial passing checks,
while GPU parity, timing, completion and delivery must be verified on real runs:

1. Build and freeze the two-source manifest, validate schemas/witnesses, and verify
   native long-output eligibility. Document any adapted tasks and missing quotas.
2. Add FIFO, deterministic H2O tie handling, per-model P+B budgets, sequential model
   loading and durable resume/checkpoint records. Reuse only exact unpressured FULL
   controls, and verify this against fresh smoke cases.
3. Implement source spans, outcome precedence, schema localization and UI grouping.
   Test invalid escapes, EOF, absent required keys, forbidden properties, enums,
   duplicate array values, nested combinators, Unicode, duplicate object keys and
   deadline-vs-EOS distinctions. Test no false early schema-error claims.
4. After approval for the specific GPU session, smoke-test FULL against native
   decoding, cache bounds/positions, uninterrupted output preservation, all models,
   and all selected scoring paths. Time representative lengths and H2O overhead.
5. Project all core work including model loads and final delivery before admitting
   it. Use remaining time for the fixed extension order, never outcome-driven task
   replacement. A bounded session cannot guarantee every uncapped output completes.
   Keep implementation checks separate from EOS completion: a recorded deadline
   with intact output and eviction traces can pass functionality while remaining
   unscorable for grammar compliance. The timing projection reserves the full
   420-second core allowance for a pilot case that reaches its 180-second deadline;
   it does not treat that observation as an estimated EOS time.
6. Sync raw artifacts to the Mac, verify checksums, then generate analysis and UI
   results locally. Maintain progress logs and session deadline protection.

No extra GPU session is started by preparing code or this document. Obtain explicit
permission for the actual GPU type/count, current hourly rate and intended runtime.
Keep the maintained RunPod lifecycle guard enabled.

Model/policy references:
- https://huggingface.co/Qwen/Qwen3-4B
- https://huggingface.co/Qwen/Qwen3-8B
- https://huggingface.co/Qwen/Qwen3-14B
- https://arxiv.org/abs/2306.14048
