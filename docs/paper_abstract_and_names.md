# Paper abstract and candidate system names

Updated: 2026-11-25. Proposal-stage language: implementation, performance results and
formal verification are not complete. `<NAME>` remains a placeholder pending selection.

## Revised abstract (150 words)

Agentic AI workloads translate natural-language intent into actions and state that must conform to JSON Schema. LLMs struggle with conformance. Constrained decoders such as XGrammar and llguidance enforce token restrictions, but incomplete schema support can permit violations, and prefix validity alone does not ensure completion within a token budget.

We propose <NAME>, a structured-generation engine that delegates JSON construction to a deterministic generator and semantic decisions to an unmodified LLM. It supports a practical subset of JSON Schema Draft 2020-12, including conditional field requirements, duplicate-free arrays, and matching-item quotas. A schema compiler produces executable plans that guide document construction, prompting the LLM for context-dependent choices and values. The generator incorporates answers and applies the corresponding schema rules. For supported schemas and declared limits, successful outputs conform by construction; unsupported schemas and unsuccessful requests produce explicit failures. Evaluation will measure conformance, completion, semantic quality, coverage, and serving efficiency against constrained-decoding baselines.

## Why this differs from the previous abstract

- Use **compiler–generator**, rather than only model–parser: the runtime constructs
  the instance, and the artifact contains deterministic JSON fragments as well as
  executable instructions. The learned component need not remain a conventional LLM.
- Name **JSON Schema Draft 2020-12** explicitly. Feature descriptions refer to the
  selected restricted fragment, not unrestricted keyword support.
- Replace **compatible overlapping key constraints** with **disjoint key-pattern
  constraints**. The current policy rejects pattern/pattern and named-key/pattern
  overlaps, even when their value assertions happen to be compatible.
- Replace **scoped uniqueness** with **array uniqueness over supported value domains**:
  the target is standard `uniqueItems`, not a new unique-by-field extension.
- Avoid unqualified claims that named baselines produce invalid outputs. A completed
  paper should tie any such claim to measured schemas, versions, settings and failure
  modes. The introduction here states the narrower compilation/completion issue.
- State conformance by construction as the proposed architecture’s contract; implementation and proof remain pending.
  Bounded execution can end in explicit failure; it is not unconditional successful
  completion or a guarantee of factual correctness. Formal verification is a planned
  extension, not an accomplished result in this abstract.
- Treat serving efficiency as an evaluation question. Deterministic emission avoids
  decoding those output spans but does not eliminate subsequent model context costs.

## Candidate names

Creative suggestions only; project, publication, package and trademark collisions
have not been checked. Do not treat these as available or uniquely identifying names.

| Name | Connection to the architecture | Assessment |
|---|---|---|
| **Inlay** | Learned content fills precisely shaped gaps in deterministic structure | Recommended: memorable and emphasizes the handoff |
| **Tessera** | Typed fragments and semantic choices assemble into a complete document | Strong alternative; emphasizes composition |
| **Scaffold** | Compiler supplies structure for learned hole filling | Immediately understandable, but generic |
| **Loom** | Deterministic structure and learned content are woven together | Short and broad; less explicit about constraints |
| **Keystone** | The compiler establishes the structural guarantees | Strong systems name; less descriptive of hole filling |

Suggested working title:

**Inlay: Compiling JSON Schema into Deterministic Structure and Semantic Holes**

Alternative, more explicit title:

**Inlay: Hybrid Deterministic and Learned Generation for JSON Schema**

## Architecture record

The full architectural discussion is recorded in
[system_architecture.md](system_architecture.md) and
[serving_and_verification.md](serving_and_verification.md), with the detailed
invariants retained in [json_generation_design.md](json_generation_design.md).

- OCaml compiler and C++ deterministic generator/mask engine are the working split.
- Artifact includes deterministic instance fragments, templates, semantic holes,
  dependencies and feasibility metadata; it is not only a control-flow plan.
- Dependency-respecting serial generation within a request; cross-request serving
  batching remains in scope. Parallel holes and a replacement learned filler remain
  future directions.
- SGLang-first integration with a portable semantic core and a later vLLM adapter is
  the current recommendation, not a completed integration or measured superiority.
- Keep typed representations, explicit transition invariants, isolated side effects,
  checked response acceptance and a reference semantics to support future proofs.
- Future proof targets separate output soundness, alternative preservation, completion,
  termination and serialization correctness. A verified compiler alone does not
  establish correctness of the C++ runtime, tokenizer or serving adapter.


## Four features to foreground in the abstract

These are planned contributions under our selected support policy, not implemented
results. The saved feature inventory audits XGrammar 0.2.8 and llguidance 1.9.1;
its baseline claims should not be generalized to every later release. It records
original-schema gaps; equivalent supported rewrites may exist. JSONformer support
is based on source/feature inventory, not a new generation run in this revision.

| Feature | Concrete benefit | XGrammar in saved audit | llguidance in saved audit | JSONformer inventory |
|---|---|---|---|---|
| Conditional field requirements (`if`/`then`/`else`) | Delivery requires an address; pickup does not | Conditional rule ignored | Strict compilation rejects unsupported conditional | Not enforced |
| Presence dependencies (`dependentRequired`; presence-only `dependentSchemas`) | Selecting a processing profile requires its source | Dependency ignored | Strict compilation rejects | Not enforced |
| Duplicate-free arrays (`uniqueItems`) | A role list cannot repeat a role | Duplicate witness accepted | Strict compilation rejects; saved relaxed-mode uniqueness probe admits duplicates | Not enforced |
| Matching-item quotas (`contains`, `minContains`, `maxContains`) | A list contains exactly one administrator, not merely 1–3 total items | Matching count not enforced in illustrated cases | Strict compilation rejects | Not enforced |

Evidence: [saved feature inventory](../tools/grammar_headroom_viewer/json-features.html),
rows F10/F14/F25/F26/F38 and separating examples S1/S2/S4/S5/S6/S8. This older
inventory contains broader proposed scope elsewhere; the current
[compiler policy](compiler_support_policy.md) governs our actual target fragment.
The [saved mask probe](../experiments/results/20261109__decoder_mask_comparison/feature_masks.json)
directly records XGrammar and relaxed llguidance accepting `[1,1]` under integer
`uniqueItems`, while strict llguidance rejects compilation. Source review of
[JSONformer](https://github.com/1rgs/jsonformer/blob/main/jsonformer/main.py)
is separate from those decoder mask experiments.

Keep the restrictions explicit in the paper: isolated finite-controller conditions,
positive presence dependencies, supported unique-item domains and a supported single
matching predicate. Do not advertise arbitrary compositions of these features.
Omit overlapping key constraints because we reject them; omit general `oneOf`,
regexes and recursion as differentiators because the mere keyword is not a shared
baseline gap. Keep the abstract version-neutral; put audited versions, rejection
versus unenforced behavior, and rewrite comparisons in the evaluation.


## Contribution framing: engine versus plug-in

Recommendation after reviewing inference-system introductions (2026-11-25): call the
contribution a **structured-generation engine**, and describe plug-in integration as
a deployment property. This identifies the compiler/runtime contribution while
“an unmodified LLM” states compatibility without implying a new model architecture.
Do not call it a complete LLM serving engine; it integrates with one.

- [XGrammar](https://arxiv.org/abs/2411.15100) introduces a structured generation
  engine, then explains its grammar-execution mechanisms and serving co-design.
- [llguidance's official repository](https://github.com/guidance-ai/llguidance) calls
  it a constrained-decoding library; its [technical write-up](https://guidance-ai.github.io/llguidance/llg-go-brrr)
  explains the parser/lexer and mask-computation design. This is official technical
  documentation, not a claim that we located a standalone llguidance conference paper.
- [SGLang](https://arxiv.org/abs/2312.07104) introduces a system, then separates its
  frontend and runtime responsibilities.
- [vLLM](https://arxiv.org/abs/2309.06180) distinguishes the PagedAttention algorithm
  from the serving system built around it.

Follow the contribution/mechanism/evaluation structure, without borrowing performance
claims or treating the noun “engine” as evidence of novelty. Preserve one-shot's
project meaning: one attempt without repair/rejection sampling, potentially several
hole calls. The 150-word abstract does not redefine it as one model invocation.
