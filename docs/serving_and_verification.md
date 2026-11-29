# Serving integration and a path to verification

Updated: 2026-11-24. Recommendations following the user's architecture refinement.
MVP remains first. Backend selection and proof tooling below are recommendations,
not completed integrations or proofs. The existing schema support policy is unchanged.

## The generator produces JSON, not merely a plan

The compiler produces a generative artifact containing deterministic output fragments,
structural templates, constrained holes, branch continuations and feasibility metadata.
The runtime executes it to construct the actual JSON instance. It emits everything
entailed by the schema and committed decisions: keys, delimiters, constant values,
forced field presence and branch-specific consequences. The model fills semantic holes.

For example, a closed required object with `kind: {const: "shipment"}` and
`method: {enum: ["pickup", "delivery"]}` admits this internal outline:

```text
{"kind":"shipment","method":<CHOICE method>}
```

The outline is an internal partial representation, not a complete JSON document.
If delivery requires an address, that branch introduces the address slot after
method selection. The compiler can determine the branch template statically without
knowing which branch the model will choose. Do not eagerly emit conditional keys
before the controlling choice is committed. A source-bound constant still needs
factual compatibility handling under the existing evidence policy.

“Parts of the JSON schema” here means instance structure/values determined by the
schema; we do not copy schema keywords into the output instance. Constraint metadata
also travels with holes. Neither a schema nor a chosen execution plan alone is the
user-facing output. Fixed fragments and parametric templates avoid materializing
every complete document or branch path ahead of time.

## Recommendation: SGLang first, portable core, vLLM second

| Concern | SGLang | vLLM |
|---|---|---|
| Candidate hook | Grammar backend objects expose token acceptance, mask filling/application and termination | Custom logits processors expose batch-level distribution transformations and request state |
| Integration work | Bridge our local domain/mask state into a backend; keep whole-document generation in our runtime | Bridge the same core into logits processing and request lifecycle; track request/row mapping correctly |
| Portability | Core generator/domain code can be reused; engine adapter is specific | Same core can be reused; SGLang adapter is not directly interchangeable |
| MVP recommendation | First implementation: explicit grammar-state lifecycle is a good conceptual match | Second integration to demonstrate portability once the core works |

This recommendation is based on interface fit, not a measured performance advantage.
SGLang's [base grammar interface](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/constrained/base_grammar_backend.py)
provides the relevant hooks. Its internal interface is not a promise of a stable
third-party plugin ABI. vLLM's [custom logits processor documentation](https://docs.vllm.ai/en/latest/features/custom_logitsprocs/)
describes initialization-time loading and batch processing, and warns that the API
is evolving. Pin releases/commits and test the integration against those versions.
A hook's existence does not establish that our complete protocol works unmodified.

Do not hand the full original schema to either engine's existing schema compiler.
Our compiler owns structural semantics; the engine adapter enforces the local hole
language. A Python binding to our C++ library is acceptable glue. Keep semantic
rules in the library, not duplicated in Python adapters. A generic compatible chat
HTTP interface does not make token-mask hooks portable.

The core interface should cover: start hole with artifact/domain and codec identity;
obtain allowed tokens; consume accepted tokens; finish/abort; release request state.
A serving adapter additionally maps request IDs to current batch rows, handles device
buffers and cancellation, and keeps reasoning separate from final-answer masking.
These are logical responsibilities, not a mandate to freeze an API before the pilot.

Start without speculative decoding. Later support needs explicit state snapshots or
rollback of speculative tokens; that is not semantic retry/backtracking over a
committed hole. Test request cancellation, slot reuse and reordered batches before
claiming cross-request isolation. An engine can apply sampling filters that discard
allowed tokens; record that separately from compiler reachability. Do not confuse
the plan's full set of feasible outputs with positive probability under greedy or
top-k sampling.

Both engines document multiple hardware targets, but platform/model/feature support
is not identical: [SGLang platforms](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/overview.mdx),
[vLLM installation](https://docs.vllm.ai/en/stable/getting_started/installation/).
Use one supported Linux GPU stack for the first integration. Test OCaml/C++ semantic
components locally with a scripted backend; do not assume all GPU engine features
work on a developer Mac. No hardware experiment is authorized or launched here.

## Verification: design the boundary now, prove incrementally

The model is an untrusted choice source. The proof should not require it to reason
correctly, follow instructions, or be honest about missing evidence. Bad responses
must fail closed. Factual accuracy remains a separate model-quality objective.

Let `Valid(S, B)` be the values satisfying the original supported schema S and the
explicit generation bounds B. Let P be a successfully compiled artifact.

| Property | Intended statement | Why separate it? |
|---|---|---|
| Successful-output soundness | Every successful execution of P returns a value in Valid(S, B) | Primary conformance theorem, even for adversarial model responses |
| Alternative preservation | Every value in Valid(S, B) is reachable through some legal choices in P | Prevents a compiler that keeps one convenient witness |
| Completion preservation | Every permitted success transition retains a successful completion within remaining resources | Stronger than allowing escape to an error from a dead end |
| Termination | Internal execution has a well-founded progress measure; each external wait has a timeout/cancellation policy | Soundness alone says nothing about hangs |
| Serialization correctness | Successful bytes decode to exactly the proven JSON value, with unique object keys | An AST-level proof alone does not establish wire correctness |

A program that always fails satisfies the first property vacuously. Therefore
soundness alone is insufficient for the project: prove reachability/completion and
measure useful successful completion separately. Abort is always available for
semantic/operational failure; it must not substitute for proving success feasibility.
Timeout guarantees assume a functioning host and cancellation mechanism. Hardware
failure and process crashes are outside the ordinary returned-error theorem.

### Low-cost implementation choices to make now

1. **Define a small typed semantics.** Separate original schema AST, normalized
   constraints, output templates and execution state. Preserve source provenance
   through normalization. Specify JSON equality, Unicode, exact numbers and limits.
2. **Keep the semantic core deterministic.** Express transitions as explicit
   state/event/result operations. Isolate GPU tensors, networking, logging, clocks
   and prompt text. Use a simple reference interpreter alongside optimized storage.
3. **Use constructors with explicit obligations.** Each branch, object and array
   constructor states what it assumes and what invariant it preserves. Hide raw
   construction of supposedly checked plans behind OCaml module boundaries.
   Types/module privacy help prevent misuse; they do not prove schema validity.
4. **Make C++ ownership and errors explicit.** Prefer owned state, immutable shared
   artifacts, checked resource arithmetic and tagged results. Avoid pointer aliasing
   across requests and hidden mutable semantic state. Do not duplicate JSON semantics
   in several adapters. Exact equality must resolve hash collisions.
5. **Treat output acceptance as a checked boundary.** Validate response framing and
   local domain membership before atomic commit; verify finite indices before lookup.
   Never trust a token solely because a serving engine reports that it was masked.
   This is acceptance checking, not a repair/retry loop.
6. **Test the future proof obligations.** Exhaustively compare small finite schemas
   with the reference semantics, including preservation of every alternative and
   all intermediate states. Differential-test serialization/masks and use C++ memory
   checking. Tests are evidence, not formal verification.

### Two future proof routes

**A. Verified semantic compiler and interpreter.** Formalize the supported schema
fragment and plan semantics, prove lowering and transition rules, then extract a
reference implementation where appropriate. Rocq is a natural candidate given its
[OCaml extraction support](https://rocq-prover.org/doc/V9.0.0/refman/addendum/extraction.html).
Handwritten OCaml does not become verified merely by resembling extractable code.
Preserving the same interfaces makes replacement of a core component easier.

**B. Verified artifact checker.** Let the compiler emit constructor-specific
certificates; a smaller verified checker establishes the relation between the
original schema, domain representations and emitted plan before serving. This can
leave compiler optimizations untrusted. It requires a sound certificate system:
checking version numbers, local types or one witness is not enough. Global
alternative preservation may need additional certificates beyond output soundness.
Design for this route, but do not build a generic proof framework during the MVP.

Both routes still need a runtime proof or refinement argument for the executing
C++ engine. A verified reference interpreter plus differential tests does not
formally verify C++. Neither route automatically proves the GPU mask application,
tokenizer, parser, serializer or FFI. List remaining trusted components explicitly.
A verified final validator could guard output soundness separately, but would not
prove the compiler, preserve alternatives or prevent generation dead ends.

**Recommended first formal milestone:** finite enums, closed objects and one isolated
conditional, including deterministic fragments and the serial runtime. Then add
constructors one at a time. Full supported-fragment verification, especially token
masking, exact domains and optimized C++, is a research task rather than a presumed
small follow-up. [CompCert's correctness discussion](https://compcert.org/man/manual001.html)
is a useful precedent for stating semantic preservation and trusted boundaries;
it does not verify our OCaml compiler or our C++ runtime for us.

## Actionable stance

Proceed with the MVP. Keep backend adapters outside the semantic core, make the
output templates explicit in the artifact, and write transition invariants alongside
each constructor. Recommend SGLang first; defer a second integration and mechanized
proofs until the first finite end-to-end slice works. Leave wire encoding, buffer
layout and most prompt tuning to implementation/testing. Fix semantic boundaries
now so those optimizations do not change the contract.
