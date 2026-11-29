# System architecture and implementation readiness

Updated: 2026-11-24. Status: agreed architectural direction, proposed implementation
boundaries; not an implemented or formally verified system. The user proposes OCaml
for compilation and C++ for the runtime, including token masks. Adopt that as the
working language split. Implementation details marked proposed remain revisable.

## Reading map and authority

**Latest model interface decision (2026-11-27):** use a persistent sequential
hole-filling conversation, with optional reference schema once and short typed
questions thereafter. See [the prompt-gen contract](sequential_prompt_contract.md).
Integrated into the experiment runner on 2026-11-28 with mask modes 0/1/2;
see [execution instructions and validation boundaries](sequential_execution.md).

| Topic | Document |
|---|---|
| Architecture, component boundaries, readiness | This document |
| Phased implementation and fixed development suite | [Implementation roadmap](implementation_roadmap.md) |
| Primary task checklist: 24 original benchmark tasks | [Contract task suite](benchmark_contract_tasks/README.md) |
| Proposal abstract and candidate names | [Abstract and names](paper_abstract_and_names.md) |
| Deterministic JSON output, serving adapters, future proofs | [Serving and verification](serving_and_verification.md) |
| Selected feature and interaction scope | [Compiler support policy](compiler_support_policy.md) |
| Compiler invariants and required construction checks | [Design §20](json_generation_design.md) |
| Serial execution, failures, experiments, future directions | [Design §§22–25](json_generation_design.md) |
| Fixed stems and three prompt interfaces | [Prompt templates](hole_prompt_templates.md) |
| Full synthetic request walkthroughs | [Walkthroughs](serial_runtime_walkthroughs.md) |
| Corpus eligibility screen, not implemented coverage | [Coverage](compiler_support_coverage.md) |

Keep large new topics in focused documents linked here rather than extending the
historical design narrative. This document consolidates the architecture without
changing the accepted feature policy. Existing history remains available.

## Architecture

```mermaid
flowchart TD
    S[Schema, pinned references, dialect, limits] --> C[OCaml schema compiler]
    C --> P[Deterministic output fragments, templates, holes and feasibility metadata]
    T[Tokenizer and backend profile] --> L[AOT token-mask preparation]
    P --> L
    L --> A[Loaded executable plan]
    A --> R[C++ deterministic JSON generator]
    U[User task and source material] --> R
    R --> H[Typed hole request and deterministic prompt renderer]
    H --> B[Serving adapter and learned model]
    R --> M[C++ local mask state]
    M --> B
    B --> F[Final response parser]
    F --> R
    R --> O[Complete JSON document or explicit error]
```

The compiler artifact includes actual deterministic JSON fragments and structural
templates with holes, not only control-flow instructions. The generator constructs
the JSON instance from these fragments and model answers; conditional fragments
become active once their controlling decisions are known. See
[serving and verification](serving_and_verification.md) for a concrete outline.

The decoder loop repeatedly consults and advances the local mask state. Schema
feasibility is not solved in that loop. The renderer binds a compiled descriptor to
runtime context; it does not interpret arbitrary schema logic or invent questions.
The logical boundaries need not be separate services.

| Component | Responsibility | Boundary |
|---|---|---|
| OCaml compiler | Resolve references, normalize without changing meaning, classify supported interactions, construct exact domains, establish completion feasibility, lower shared plans | No LLM calls; no silent approximate acceptance |
| Compiled artifact | Deterministic JSON fragments, structural templates, holes, plan operations, exact domains, dependencies, budgets and provenance | Versioned cross-language contract; no source schema interpretation needed in serving |
| AOT tokenizer preparation | Bind value languages/response codecs to a particular tokenizer and end-of-answer protocol | May be implemented using the C++ mask library before admitting requests; no per-request general feasibility solving |
| C++ runtime | Deterministic structure, dependency scheduling, counters, selected branches, recursion frames, dynamic exclusions and atomic hole commits | No general SAT/SMT, witness search or repair on the primary path |
| C++ mask engine | Permitted token transitions and completion-aware local decoding | Includes JSON escaping, partial UTF-8/token boundaries, budget state and control-plane failure frames |
| Learned model + serving adapter | Semantic choices and value filling, reasoning if enabled | Returns final framed responses; does not decide schema truth |
| Evaluation harness | Independent validation, semantic scoring, coverage and timing | Existing Python studies remain useful; not production runtime code |

AOT does not mean a table for every possible prior string or hashset. The compiler
may establish an exact update procedure parameterized by commitments and remaining
resources; runtime performs that bounded update. Each such procedure still needs a
concrete construction and invariant before claiming support.

## OCaml and C++ boundary

OCaml is a reasonable fit for typed schema/plan trees, normalization and explicit
compiler outcomes. C++ is a reasonable fit for mutable per-request state, automata,
token-mask buffers and in-process serving hooks. Neither language establishes
correctness by itself. Cross-language agreement is a new testing obligation.

**Proposed first boundary:** an OCaml command-line compiler writes a versioned,
inspectable plan file; C++ loads it once. Avoid a per-token OCaml/C++ FFI. Use a
simple JSON encoding initially, with exact decimals/large integers encoded as
strings, explicit operation tags and stable IDs. A binary encoding is a later
optimization if artifact loading/size matters. The runtime uses its loaded native
representation, not repeated JSON parsing.

The format must define operation semantics, exact value equality, Unicode/escaping,
number representation, budget units, error outcomes and provenance. Reject unknown
versions or incompatible tokenizer/profile identities before generation. Artifact
checks validate structure and compatibility; they are not a formal proof checker.

Own the schema compiler, generation plan, runtime and mask logic as requested. Reuse
well-tested low-level libraries for JSON parsing, arbitrary-precision arithmetic,
Unicode and tests where helpful; choose actual packages during implementation.
Reuse a model inference engine initially rather than rebuilding model kernels.
This interpretation of “from scratch” is a recommendation for the project boundary,
not a claim that the user has selected individual dependencies.

## Execution of one request

1. Load an already prepared artifact matching schema, dialect, limits and tokenizer.
2. Bind task/source and initialize request state. Advance deterministic instructions.
3. At a semantic breakpoint, bind a typed request: fixed stem, feasible domain,
   original constraints, limits, committed prerequisites and failure options.
4. Submit it to the model. In the constrained arm, mask local responses at each
   decoding step. Reasoning is separate; final answers alone enter the parser.
5. Parse the completed response. Commit the typed value and update all relevant
   budgets, exclusions and match counts atomically, then resume the plan.
6. Return the complete document, or a terminal explicit error. Never publish a
   partial document as a successful result. No automatic retry in the baseline.

One active hole per document. Any dependency-respecting order is valid; a logged
stable decision-ID tie-break is the initial recommendation. Array element order
is preserved. Parallel holes and an alternative learned filler are future work.
Batching ready model calls from different requests remains in scope for serving.

Example: a delivery/pickup choice uses CHOICE; choosing delivery activates a required
address VALUE hole; labels use a LIST hole. The runtime evaluates the conditional,
emits keys/braces and maps choice indices to actual enum values. There is no separate
model question asking whether the conditional should be true.

## What is settled, and what remains open?

| Area | Status | Needed before its implementation is complete |
|---|---|---|
| Division of work | Settled | Compiler proves structural feasibility; runtime executes; model supplies semantics |
| Supported fragment | Selected policy, not implemented coverage | Exact constructor and rejection diagnostics per feature/interaction |
| Scheduling and errors | Settled serial baseline | Port protocol, native completion/refusal handling and atomic commits |
| Prompt interface | Typed packet and fixed stems defined | Compare three adapters, descriptions, reasoning and grouping empirically |
| Plan representation | Logical contents settled; wire format open | Operation definitions and shared OCaml/C++ fixtures |
| Budget accounting | Important unresolved correctness detail | Define structural/output vs response/reasoning budgets, tokenizer costs, closure reservations and remaining-resource updates |
| Value masking | Scope settled; algorithms not all established | Exact token transitions for strings/numbers/lists and incremental exclusions; preserve completion, not only prefix validity |
| Serving integration | Important unresolved performance detail | Recommend SGLang first with a portable core and later vLLM adapter; validate hooks and measure context/transfer costs |
| Proof scope | Invariants specified; no completed proof | Keep a small deterministic semantic core now; later prove constructors/checker and runtime refinement (see verification document) |

These uncertainties do not require another feature-design round before writing any
code. They do prevent claiming the entire baseline is implementation-ready or that
performance and correctness guarantees have already been established.

### Budget distinction that must be resolved early

The JSON value's size, serialized document size, hole response token count, reasoning
budget and model context capacity are different resources. An index response `1`
can expand to a long enum string without asking the model to generate that string.
Conversely, a short document can require several long prompt prefills. Count each
resource separately; document-size feasibility does not prove model-call feasibility.

Start the finite-choice slice with exact enumerated response costs and sufficient
explicit per-call reservations. Before general string/list support, specify how
all permitted tokenizations, escaping and termination fit the budget. Do not use
conservative budget pruning that silently removes values inside the declared
supported limits. If an exact construction is unavailable, report that honestly.
Runtime still performs numeric/domain state updates; arbitrary-precision AOT work
does not imply all numeric runtime work is zero-cost.

### Serving detail that must be measured

Generating structure deterministically saves model decoding steps. If later holes
need that structure in their prompts, the model must still process the relevant
context. Initially use independent hole calls with explicit task/source and committed
prerequisites for clarity; compare context reuse later if justified. Measure total
prefill/context cost, generated tokens, mask cost, host/device transfers and end-to-end
latency. Cross-request batching is an opportunity, not an established speedup.
A generic text API is insufficient for our own token masks unless it exposes the
necessary decoding hooks. The serving adapter choice must satisfy this requirement.

## Start implementation with a complete small slice

| Step | Deliverable | Acceptance gate |
|---|---|---|
| 1. Shared plan contract | Small operation set and artifact fixtures | OCaml output and C++ loader agree on values, indices, errors and versions |
| 2. Finite-domain compiler/executor | Closed objects, constants, enums and one isolated finite-controller conditional; scripted model responses | Enumerate the small valid output set: no invalid outputs, no lost alternatives, no dead ends |
| 3. Real model and masks | One selected backend, enum indices, native completion and failure route | Masked token traces match the finite response language; forced failures remain errors; measure full request cost |
| 4. Extend exact constructors | Strings/DFA, numbers, arrays and selected interactions, then recursion | Per-constructor correctness, tight-budget and small-domain exhaustive checks; independent schema validation |
| 5. Broader evaluation | Accepted benchmark families, three prompt interfaces and mask ablations | Report actual acceptance, first-attempt completion, semantic quality, compile/runtime cost and resource failures separately |

This sequence does not narrow the accepted target policy; it prevents advertising
unimplemented constructors as supported. The shipping walkthrough with a free-text
address belongs after the scalar-string slice; the first conditional fixture uses
finite address alternatives to test the full handoff exactly.

Target benchmarks remain Benchson, mdonigian and ExtractBench for semantic quality
plus schema conformance, and JSONSchemaBench and SchemaBench for conformance. Use
appropriate available task labels/judges; semantic quality is not implied by schema
validation. Existing eligibility counts are not results for the new compiler.

## Paper and implementation originality

There is no general requirement that a systems paper implement all components from
scratch. For example, [OSDI '26's review criteria](https://www.usenix.org/conference/osdi26/call-for-papers)
focus on contribution, novelty, significance, correctness and demonstrated benefit;
they do not impose a from-scratch implementation rule. [OSDI artifact evaluation](https://www.usenix.org/conference/osdi26/call-for-artifacts)
concerns research artifacts and their evaluation. Check the actual target venue
when selected. Owning the novel compiler/runtime can improve clarity and experimental
control; rewriting standard libraries or inference engines is not itself novelty.
Credit dependencies and baselines, and distinguish formal proofs, implementation
testing and empirical semantic accuracy. Do not claim “formally verified” from tests
or from OCaml's type system alone.

## OCaml compiler representations

See [the compiler architecture checkpoint](ocaml_compiler_architecture.md) for the typed plan IR, pass interfaces, and remaining schema-AST migration.
