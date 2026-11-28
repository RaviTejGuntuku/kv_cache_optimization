# Grammar-aware context compaction: working research notes

Created: 2026-10-06

Status: discussion notes to refine. No experiment results or compaction policy are claimed here.

The proposed first-study design is in [grammar-aware compaction headroom](../experiments/specs/grammar_aware_compaction_headroom/EXPERIMENT.md). It is a design draft; no GPU experiment has run.

## Central research question

> Can the context-free grammar of a formal language serve as a useful signal for compacting context?

The scope includes code, custom DSLs, and other formal-language text. We are investigating whether grammatical structure, including parser state available online, can inform what information to preserve and how to represent it more compactly while maintaining useful LLM behavior. The useful signal, representation, compaction mechanism, and evaluation targets remain open research choices.

Research questions within this broader investigation:

- Among historical positions that look unimportant now, do online parser features predict which positions receive substantial attention later?
- Do existing context-reduction methods cause meaningful generation-quality losses on code and other formal languages?
- Which failures increase: output formatting, syntax, static semantics, runtime behavior, or task correctness?
- Where do those losses occur as input length, output length, nesting, and memory budget change?
- Do online grammatical features explain future attention or sensitivity to compaction beyond token identity, recency, and attention history?
- Does the answer change when grammar-constrained decoding is enabled?

Future-attention prediction is one worthwhile line of investigation. Attention is a candidate proxy for importance; predicting it is neither sufficient to establish useful compaction nor a prerequisite for every way grammar might help.

The investigation remains open to eviction, quantization, merging, learned or optimized latent compaction, and other representations. A positive parser signal does not select the eventual mechanism.

## Motivation and scope

**Motivating intuition:** companies use custom DSLs and programming languages whose syntax, APIs, and conventions may be supplied through documentation and examples in the prompt. As context grows and its representation is compacted, generation may lose access to information that is especially important for these less familiar languages.

This suggests investigating whether explicit online grammatical structure helps characterize that loss. It does not establish a guarantee that grammar-aware compaction can preserve quality.

Two sources of dependence must be distinguished:

1. **Input context:** language documentation, examples, schemas, domain rules, and existing source code.
2. **Generated history:** the partially generated program or formal-language string and its outstanding grammatical constructs.

The generated program's parser state does not automatically identify which paragraph of a manual is important. Likewise, a complete source file in the prompt need not share an active grammatical invocation with the output. Analyze input-context loss and generated-history loss separately.

Only information available at the observation time may be used as an online feature. We are not proposing variable liveness analysis, def-use analysis, or reasoning from the eventual completed output.

The supplied proposal is background, not a prescribed sequence of research stages. The immediate aim is to understand the problem and the available signals.

## What comes from the GFG paper

Pingali and Bilardi represent a grammar using scan, call, and return edges. A valid traversal must return to the matching call site. Their nondeterministic GFG automaton records a graph location and a stack of return locations; the general recognition treatment represents multiple possibilities through tagged state sets.

**Pending return context is derived from the call-return stack.** It is not an independent source of information. Call depth is another summary of that stack. We list them separately because they ask different questions about the same parser state.

Here, a grammar call means entering a nonterminal. It is not the generated program's runtime function call. A source-level function call can involve multiple grammar invocations, and grammar calls also arise for expressions, statements, and other constructs.

The paper establishes properties of parsing. The relationship between those parser states and LLM attention or KV sensitivity remains empirical.

## Initial feature set

Let `i` identify a historical LLM-token position and `t` the current generation step. Some features describe position `i` relative to time `t`; others describe the current prefix as a whole.

The LLM correspondences below are hypotheses to measure, not established mappings between a parser and transformer internals.

| Parser feature | Definition and question answered | LLM measurements to associate with it | What an association would reveal |
|---|---|---|---|
| **1. Terminal identity and type** | Record the exact terminal, such as `(` or `return`, and its grammar/lexer category, such as identifier, operator, literal, or delimiter. **What kind of symbol is this historical position?** | Future attention peak, cumulative attention, and recurrence at that position; sampled prediction sensitivity to compaction. | Whether particular symbols tend to be revisited or are sensitive to representation changes. This is the simple baseline for richer parser features. |
| **2. Current grammar-call depth** | Number of outstanding grammar invocations at the current step, using a fixed grammar and counting convention. **How deeply nested is the parser now?** | Distribution of attention over history; next-token loss; syntax and task failure rates under compaction. | Whether nesting changes attention behavior or sensitivity. Depth alone cannot identify which historical position matters. |
| **3. Open versus completed constituent** | For a historical position, record whether a specified enclosing constituent has completed by `t`. Name the level: argument, expression, block, etc. **Are we still generating the structure containing this position?** | Future attention to that position, comparing cases with similar age, token type, and historical attention. | Whether unfinished structure predicts renewed attention beyond recency. Completed does not mean unimportant. |
| **4. Pending return context, derived from the stack** | Record the caller production and matching return location for an outstanding invocation. Preserve its source origin so it can be associated with historical positions. **What production will parsing resume when this invocation finishes?** | Attention to earlier caller-associated spans around the return; prediction sensitivity at that point. | Whether generation revisits earlier context when it resumes an enclosing construct, despite low intervening attention. |
| **5. Completion/return event** | Record when a production completes or an invocation returns to its caller; distinguish these events where the parser does. **Did a grammatical transition just occur?** | Attention immediately before and after the event; changes in prediction error under compaction. | Whether structural transitions coincide with changes in which historical information the model uses. |

### One example

```python
result = g(a, h(b, c))
```

While generating `c`:

- **Terminal type:** `b` and `c` are identifiers; parentheses and commas have other grammatical roles.
- **Depth:** several grammar invocations associated with the inner and outer calls are outstanding. Their count depends on the actual grammar.
- **Open/completed:** the argument `a` has completed, while its enclosing `g(...)` call remains open.
- **Return context:** finishing the inner `h(...)` construct resumes an enclosing argument-list production within `g(...)`.
- **Return event:** that resumption can be timestamped and aligned with attention measurements.

**Specific intuition:** attention to an outer construct may fall while generating an inner construct and rise when returning to the outer construct. This is a hypothesis, not a required behavior of the LLM.

### Recording conventions that need to be fixed

- **Constituent level:** “open production” is underspecified without naming the production or enclosing level. An identifier can be complete inside an unfinished argument list and block.
- **Position versus prefix:** terminal role and constituent status can differ by historical position. Current depth and transition type are global; interactions with historical roles may make them useful for distinguishing positions.
- **Terminal-to-token alignment:** grammar terminals and LLM tokens do not have a one-to-one relationship. Preserve byte spans and overlap mappings, including partial terminals.
- **Grammar version:** helper rules and recursion transformations affect grammar-call depth. Record grammar/parser versions and distinguish parser depth from source-level nesting.
- **Multiple viable parses:** an incomplete prefix may admit multiple parser states. Preserve alternatives or explicitly defined summaries rather than selecting a parse using the future output. State counts are not parse probabilities.
- **Parser failure:** distinguish an incomplete but viable prefix, a genuinely invalid prefix, and an error-recovered parse. Do not silently use recovered states as exact states.
- **Root productions:** an always-open file/root production should not make every position appear structurally interesting.
- **Instrumentation:** XGrammar or another parser supplying token masks does not imply that its public interface exposes every feature in this table.

We are deliberately deferring numerical “structural distance” metrics. Their definitions and dependence on grammar representation were unclear in the discussion. The five features above are the starting vocabulary.

## LLM measurements

Keep these three kinds of measurements separate.

| Measurement | Question answered | Limit |
|---|---|---|
| **Future attention** | Does a historical position receive substantial attention later, despite being cold now? | Attention is a proxy, not a guarantee of causal importance. |
| **Prediction sensitivity to compaction** | On matched prefixes and continuations, how much does a specified representation change perturb next-token probabilities or loss? | Sensitivity depends on the operation, retained context, and horizon. Distribution changes need not hurt task correctness. |
| **Generation quality** | Does compaction introduce formatting, syntax, compilation, runtime, or task failures relative to full KV? | A final program-level outcome is difficult to attribute to one earlier position. |

### Future attention recurrence

Possible targets for historical position `i` at observation time `t`:

- Largest attention weight received in a fixed future horizon.
- Cumulative attention received in that horizon.
- Number of future steps at which the position is highly attended.
- Time until the next substantial attention event.

Definitions of “cold now,” “substantial,” and the horizon remain to be fixed using development data. Retain layer/head identity. Compare absolute weights and within-head ranks, since context length affects attention scale. A maximum over all heads and all time can overemphasize isolated events.

Use full-KV reference trajectories for reference future-attention labels. Features stop at `t`; future data is used only for labels. Keep successful and unsuccessful reference trajectories distinguishable.

For the future-attention question, compare whether parser features add predictive information beyond historical attention, age, and terminal identity/type. Split by task, repository, or generated program family rather than randomly splitting nearby tokens from the same trace.

### Limits of attention as a proxy

Attention weights measure routing at a particular head and step. The effect of removing or altering information also depends on value vectors, output projections, redundancy, other layers, and subsequent queries. Historical attention can miss later use; future attention can still be redundant.

That does not disqualify attention as a practical proxy. We can first characterize recurrence and use sampled interventions to assess whether it corresponds to consequential information. Complete mechanistic interpretation is not a prerequisite.

Use both fixed-continuation replay, which compares the same token history, and free generation, which captures accumulated quality effects. After trajectories diverge, later attention matrices no longer describe identical prefixes.

Full attention-matrix logging can be expensive and can change the inference path. Plan sampled rows or online summaries for larger runs; keep instrumentation overhead separate from serving-performance measurements.

## Classify failures before assuming a CFG opportunity

### Mutually exclusive primary outcomes

Assign exactly one primary outcome per run by applying the following checks in order. These are observable evaluation outcomes, not mutually exclusive underlying causes. Keep raw diagnostics and secondary explanatory tags separately.

Before this classification, mark broken reference solutions, missing harness dependencies, GPU failures, and evaluator failures as **unscorable infrastructure cases**. Report their count; exclude them from model-quality denominators. A dependency invented by the generated program is a model failure, not automatically an infrastructure case.

| Order / primary outcome | Exclusive assignment rule | Concrete example | Relevance to CFG investigation |
|---|---|---|---|
| **1. Generation cut off** | The runner forcibly ends generation at a token/time limit or cancellation. Do not infer this from a parser error. | The runner hits its generation limit after `return max(`. | Censored generation; record separately from syntax failures. Even a parseable artifact at the limit remains in this primary category, with parse/test outcomes retained as diagnostics. |
| **2. Output-contract failure** | Generation ended normally, but the predeclared artifact extraction/assembly contract cannot produce a candidate. | A code-only task receives only “Use a loop to add the numbers,” or a patch task receives an unextractable patch. | Could involve output format or instruction following. Does not establish a source-language syntax failure. |
| **3. Syntactic failure** | A candidate was extracted and assembled, but source-language lexing/parsing fails. | Python `return (x + ]`, or an unclosed string followed by normal EOS. | Direct evidence to investigate grammar if compaction increases the rate. An EOS after an unfinished construct belongs here, not in externally cut-off generation. |
| **4. Wrong result** | The candidate is syntactically valid, but fails required validation or task tests: incorrect output, compiler/type error, exception, crash, or program timeout. | Addition task with inputs `(2, 3)`: expected `5`, actual `-1` from `return a - b`. Empty-list task: expected `0`, actual `IndexError` from `return xs[0]`. | Task correctness degraded despite valid syntax. Investigate whether parser features help explain sensitivity; this category alone does not establish a grammatical cause. |
| **5. Pass** | All prior checks pass and every applicable test/oracle accepts the result. | `return a + b` passes the addition tests. | Success under the available tests, not proof of universal correctness. |

For every wrong result, record and show the task/test input, **expected** output or behavior, and **actual** output or error. If validation prevents execution, show the expected task behavior alongside the actual compiler/validation error; do not invent an observed output. Preserve raw diagnostics without dividing the primary outcome by whether an error was detected statically or dynamically.

Use a syntax parser to identify syntactic failures; a compiler's generic failure code alone does not establish a syntax error. Syntactically valid candidates with subsequent compiler or execution errors belong to wrong result. Program timeouts under the declared test budget also belong there; infrastructure failures that prevent evaluation remain unscorable.

For completion tasks, parse the assembled prefix + completion + supplied suffix, not the completion alone. A partial expression may be the correct requested artifact. Pin the extraction contract and reject ambiguous extraction; do not silently repair the output.

### Structural explanations are secondary tags

Remove “wrong but grammatical structure” as a primary outcome: it is an explanation for a wrong result. Instead attach an evidence-backed secondary tag such as `wrong_grouping`, `wrong_branch_attachment`, or `wrong_argument_position`.

Example: the task requires `(a + b) * c`, but the model emits `a + b * c`. For `(a,b,c)=(2,3,4)`, it returns 14 rather than 20. The primary outcome is **wrong result**; the secondary tag is **wrong grouping**. This is potentially interesting for CFG features even though the source parses. Secondary tags require reference/task evidence or manual review and may remain unknown.

Report full-KV success to compacted failure transitions, the reverse transitions, and overall outcomes. Do not report only the net score difference or only the subset where full KV succeeds.

**Promising evidence:** structural features predict recurrent attention or compaction sensitivity after baseline controls, particularly around transitions or outstanding calling contexts.

**Weak evidence:** deep examples fail more often without controlling for length/difficulty; correlations vanish after token-type/age controls; or quality loss is unrelated to parser features.

## Constrained decoding as an experimental dimension

| | Full KV | Compacted representation |
|---|---|---|
| No grammar mask | Baseline competence | Quality loss without grammatical constraints |
| Grammar mask | Effect of constraints alone | Remaining loss within constrained generation |

XGrammar is a candidate for the masked condition where grammar and tokenizer support are verified.

Record before masking:

- Total next-token probability mass assigned to illegal tokens.
- Whether the unmasked highest-probability token is illegal.
- Whether the step has meaningful legal alternatives or is effectively forced.

Constraints can hide grammatical degradation and change subsequent trajectories. The parser also carries external structural information: it may know which closer is legal even when the model's compacted context no longer preserves that distinction. Correct legal choices and task semantics remain open problems.

Keep grammar contents, prompt information, and decoding settings matched within comparisons. Do not embed the target answer in a task-specific grammar. Log incomplete termination separately even in constrained runs.

## Recommended benchmark and workload shortlist

This is a concrete proposed starting suite, subject to a local evaluator/compatibility smoke check. It is not an instruction to launch a full study.

| Role | Specific benchmark/workload and link | Task and quality evaluation | What it stresses |
|---|---|---|---|
| **Harness check** | [HumanEval+ through EvalPlus](https://github.com/evalplus/evalplus) | Complete Python functions; assemble source, parse, and run the enhanced tests. Start with 20 fixed examples; retain the full suite as a regression check. | Establishes that generation, cache intervention, and scoring work. Short tasks are not the main long-context claim. |
| **Main real-code benchmark** | [ExecRepoBench](https://execrepobench.github.io/) | Python repository infill, prioritizing function and multiline completions over tiny spans. Score reconstructed files with repository tests and the primary outcomes above. | Primarily probes **input-context** compression: released missing spans are short. Audit test coverage and environment reproducibility. |
| **Public JSON headroom workload** | [JSONSchemaBench](https://github.com/guidance-ai/jsonschemabench), using its [lm-evaluation-harness task](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/jsonschema_bench/README.md) | Given a real JSON Schema, generate a JSON instance. Measure JSON validity and schema compliance with full KV and at actual compaction budgets. | Checks whether compaction disrupts a known output format, and at which input/output lengths. The released items supply schemas, not independent task answers; compliance alone cannot measure semantic correctness. |
| **Later language replication** | [MultiPL-E Java](https://github.com/nuprl/MultiPL-E) | Compile and execute translated function tasks. | Checks whether Python findings persist with braces and static typing. It is a short-task language control, not the principal long-context benchmark. |

### What one example looks like and how it is scored

The examples below are *schematic*, not verbatim benchmark rows. For every workload, preserve the raw model continuation, apply a predeclared extraction rule, parse the candidate, run the benchmark's evaluator, and keep expected versus actual outcomes for failures. The official score and our diagnostic outcomes serve different purposes.

| Workload | Given to model → model generates | Reference and evaluator | What this workload can actually establish |
|---|---|---|---|
| **HumanEval+** | Python function signature/docstring and perhaps tests/examples → function body or complete function, depending on the pinned chat prompt. Example: `def add(a,b): ...` → `return a+b`. | EvalPlus assembles a submitted `completion` with the prompt or accepts a self-contained `solution`, then executes original HumanEval tests plus additional generated tests. Report one-sample pass rate under fixed decoding, with original and enhanced test results separately. | A smoke/regression check for executable Python completion. Short prompts and outputs give little natural context pressure. Chat prompting and EvalPlus sanitation must be fixed and recorded. |
| **ExecRepoBench** | Other-file snippets + current-file prefix and suffix with a hole → *only the missing middle code*. Example: prior `def f(...):`, later `return result`, context in another file → `result = helper(...)`. | Insert middle between the exact prefix and suffix, place the file in the specified repository, run its unit tests; executable pass@1 for a single sample. Exact match/edit similarity with the original middle are optional diagnostics, since equivalent code can differ. | Tests retention of remote file facts, APIs, and nearby syntax across a long **input**. The released [dataset](https://huggingface.co/datasets/CSJianYang/ExecRepoBench) currently has 1,164 rows; its viewer shows `middle_code` lengths of 11–495 **characters**, so it is weak evidence about long generated history. The [released evaluator instructions](https://github.com/qwenlm/qwen3-coder/blob/main/qwencoder-eval/base/benchmarks/ExecRepoBench/README.md) use repository environments and an 8K context setting. |
| **JSONSchemaBench** | A real-world JSON Schema → a JSON value that satisfies it. | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/jsonschema_bench/README.md) reports `json_validity` using a JSON parser and `schema_compliance` using a JSON Schema validator. | Public format-compliance check. [The released corpus](https://github.com/guidance-ai/jsonschemabench) contains schemas and IDs, with no task-specific answer to verify. A valid but arbitrary value may pass. Its easy/medium/hard tasks have approximate 2K/3K/10K prompt-context needs; realized output length must be measured. |
| **MultiPL-E Java** | Java method signature/comment derived from a HumanEval task → Java method body. | The [MultiPL-E evaluator](https://github.com/nuprl/MultiPL-E) combines completion with translated tests, compiles, runs, and reports test pass/pass@k for sampled generations. Record compilation diagnostics as actual errors under **wrong result** when syntax is valid. | Checks transfer to Java syntax and a static compiler, but inherits short-task and benchmark-familiarity limits. |

For ExecRepoBench, verify that the unmodified reference middle passes in every chosen repository environment and that tests exercise the infilled behavior; exclude broken environments as unscorable. A repository-wide test pass can be weak if the affected function is never tested. The dataset site and project abstract give inconsistent rounded sample counts; use the pinned dataset revision and its actual 1,164 rows rather than quoting the abstract.

For JSONSchemaBench, pin the schema revision and validator draft, exclude or separately count unsatisfiable schemas, and record unsupported keywords in constrained decoders.

JSON text has recursive syntactic structure, but JSON Schema constraints are not all captured by a context-free grammar. Track the JSON parser's online stack separately from the schema path/allowed-value state, and label any feature requiring schema semantics. A schema violation after valid JSON parsing is a **wrong result** under the primary taxonomy, with `schema_violation` as a diagnostic; malformed JSON is a **syntactic failure**. Report JSON validity and schema compliance separately. JSONSchemaBench has no task-specific correctness oracle.

### What is static about the JSON grammar?

There are two possible fixed inputs to the online parser:

1. **One grammar for JSON syntax.** [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259) specifies recursive objects and arrays, strings, numbers, booleans, and null. This grammar is unchanged across benchmark items. It knows that a prefix such as `{"items":[` has an open array inside an object, but does not know whether `items` is a required key or what its elements should mean.
2. **One grammar compiled from each item's schema before decoding.** A schema saying `status ∈ {"ok", "error"}` and `items` is an array of booleans can be converted to a grammar resembling `Object → {"status": Status, "items": [Bools]}`; `Status → "ok" | "error"`; `Bools → ε | Bool (, Bool)*`; `Bool → true | false`. Whitespace/string escaping and alternative object-key orders are omitted from this pedagogical sketch. The compiled grammar is fixed for that *item*; its parser state advances with each generated token. [XGrammar documents both built-in JSON and per-schema compilation](https://xgrammar.mlc.ai/docs/latest/api/python/grammar_compiler.html).

The second grammar may cover only a subset of all schema-valid serializations. For example, XGrammar's default fixed property order validates required keys and prevents duplicates; its `any_order` option permits other orders but documents weaker presence/uniqueness checks. Neither setting should be assumed equivalent to an independent JSON Schema validator. Some schema keywords impose value relationships, such as `uniqueItems`, that a simple CFG does not enforce. Validate final outputs independently and log which schema constraints the grammar compiler supports.

For the headroom study, **the schema may be present in the prompt even if the parser uses a copy compiled before decoding**. That copy gives the analysis instrument external structural knowledge; a decoder mask gives it to generation too. Keep those conditions separate. A known schema does not imply compaction matters: record prompt/output lengths and verify that the chosen method actually changes the cache before using an item as evidence.

**Common comparison:** for each same task and decoding setup, run full KV and a compaction condition at a recorded **achieved byte budget**. Report full-KV pass rate, compacted pass rate, paired pass→fail and fail→pass counts, syntactic-failure transitions, and task/test-level expected versus actual examples. Separate prompt-KV, generated-history, and combined interventions; identify when each method first changes the representation. A grammar-feature/attention correlation is a diagnostic measurement, not the benchmark's quality score.

Initial data-feasibility sample: 20 fixed examples per selected public benchmark. This is for checking the harness, not estimating rare failures. After validation, propose 200 held-out cases per main workload, stratified by available lengths/structure; increase counts if confidence intervals cannot resolve the effect. Report every sampling/filter rule and full-KV outcomes, including failures.

Proposed workload axes:

- **Input-context pressure:** target roughly 2K, 8K, and 16K input-token conditions where context construction supports them. Keep the task/output comparable; add or reposition controlled examples or source context. Label departures from official benchmark prompting as derived workload variants.
- **Generated-history pressure:** measure realized output lengths and when compaction triggers. The current shortlist may have limited long-output coverage; ExecRepoBench's released spans are short. A later long-code workload would need its own validated evaluator.
- **Structural variation:** stratify observed JSON nesting, open constituents, and completed siblings where the public schemas and outputs provide enough variation. Measure realized grammar-call depth and token length.
- **Context-location variation:** record where relevant schema rules or repository definitions appear in the input. Modified prompt variants must be labeled separately from official benchmark conditions.

Do not run a full Cartesian product initially. Start with native benchmark conditions, then add length/structure analyses around observed degradation. Keep prompt-side and generated-history compaction distinguishable.

Longer prompts should contain controlled useful examples, schemas, or domain context. Arbitrary padding alone is not evidence of practical context dependence.

Check reference solutions, ambiguous specifications, whether tests exercise the completion, and whether removing relevant context affects baseline performance. Keep reduced-context controls distinguishable from KV-compaction experiments.

A code/DSL-only generated artifact simplifies evaluation. Use a defined output span and stopping rule; record formatting violations instead of silently choosing a convenient code block. Natural-language task instructions can remain in the input.

## Recommended models with exact links

| Model | Proposed use | Caveat |
|---|---|---|
| [Qwen/Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | Earlier exploratory alternative; not selected for the first study | Older model; insufficient by itself to establish stronger-model behavior. Use initial input + output lengths within its default 32,768-token configuration; longer-context YaRN settings would be a separately recorded condition. |
| [Qwen/Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) | **Selected for the first headroom study:** coding model with native 256K context, GQA, non-thinking output | About 30.5B total / 3.3B active parameters; memory planning must include all resident weights. Verify each method's implementation on this architecture. |
| [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | **Optional replication:** different-family control | Generalist and older; use to test specificity rather than as a frontier coding claim. |

Keep model-weight precision fixed while changing the context representation. Detailed paired diagnosis can start with deterministic decoding, followed by a fixed sampling configuration for key findings.

Hybrid-state models such as Qwen3-Coder-Next require a separate accounting of attention KV and other recurrent state. They are a possible extension rather than a directly interchangeable baseline.

## Headroom-study outline

The immediate deliverables are observations, not a grammar-driven policy:

1. **Failure curves:** error categories and test success versus achieved representation bytes, input length, and generated length.
2. **Attention recurrence:** incremental prediction from the five parser features, especially among currently cold positions.
3. **Sensitivity:** matched-prefix prediction changes and free-generation quality under existing representation changes.
4. **Constraint effects:** which degradation disappears, persists, or becomes hidden with grammar masking.

Use the proposed small feasibility samples above to validate the real measurement path before increasing run size. Expand around informative quality declines and use paired uncertainty estimates; rare errors require more examples than common ones. The proposed counts are planning targets, not a power analysis or a commitment to launch a full sweep.

Separate prompt compression, generated-history compaction, and combined conditions. Original SnapKV principally targets prompt KV; adapting a method to periodic decoding must be labeled as an adaptation. Record when compaction actually triggers.

Existing token-selection, quantization, and latent-compaction methods are probes of different failure modes. Compare achieved byte budgets, including metadata and retained buffers, rather than equating token retention with precision reduction. Do not treat every method's operating point as directly equivalent.

GPU execution follows the repository rules: the user submits Vista jobs; no RunPod session is provisioned without specific authorization; raw measurements are synced to the Mac before analysis.

## Trace-inspection UI specification

The UI is a research instrument for explaining individual runs and comparing outcomes. It should support any grammar-backed text and recorded compaction method. A useful default screen is one selected task, its full-KV and compacted outputs, and a shared timeline.

| UI area | Required content and interaction | Research question it helps answer |
|---|---|---|
| **Run browser** | Filter by workload, model, method, achieved budget, XGrammar on/off, and primary outcome. Open a full-KV/compacted pair. Show trace provenance and missing instrumentation. | Which failure regime are we inspecting? |
| **Prompt/source pane** | Exact system/user messages, DSL grammar/examples, repository snippets, file boundaries, and token offsets. Fold long sections without changing the recorded prompt. | What information was actually available to the model? |
| **Generation pane** | Play, pause, step one token, scrub, and jump to compaction/call/return/first-divergence events. Render only the observed prefix by default; explicitly toggle future reference output. | When did the paths diverge, and what was being generated? |
| **Parser pane** | The five features, current productions, call-return stack, source origins, and open/completed spans. Show ambiguous or failed parser state explicitly. | What structural information was available at that instant? |
| **Representation overlay** | Select layer and KV head. Color source spans by actual retained, quantized, released, offloaded, or merged status. Show precision, represented positions, provenance, and measured bytes. | What did the method actually change? |
| **Importance overlay** | Switch among historical attention, policy score, future attention, and sampled intervention cost. Each includes its units, horizon, and provenance. Future measurements are labeled hindsight. | Did apparent unimportance precede renewed use or measurable sensitivity? |
| **Selected-token inspector** | Token text/ID/byte span, grammar terminals, parser features, attention history, method score, action time, and later attention if recorded. Display “not measured” for missing values. | Why is this particular position interesting? |
| **Outcome pane** | Exclusive primary class, raw parser/compiler/test diagnostics, task/test input and expected versus actual output or behavior for every wrong result (actual may be an error), termination reason, and optional reviewed structural tags. | What precisely failed, and what evidence supports that classification? |

### Meaning of “important” and “okay to delete”

These are separate displays, not one inferred ground-truth label:

1. **Policy judgment:** “method assigned low priority” or “method selected for release,” using the method's recorded score/rule.
2. **Actual action:** what happened to the representation, including compaction without deletion.
3. **Observed attention:** historical or future attention, labeled with its time window.
4. **Intervention evidence:** “no measured degradation for this tested operation/horizon” or a measured loss increase, when an experiment exists.

Never label a span universally “safe to delete” merely because it is cold or its production completed. The UI can expose a method's delete-candidate label while identifying whose judgment it is. For a latent slot without exact token attribution, show the source region/provenance or “attribution unavailable.”

### Comparison and recording rules

- Fixed-continuation replay can align identical token positions; free generations need separate cursors after divergence. Mark the first divergence and do not imply later tokens are equivalent merely because their step numbers match.
- Token selection highlights its source span and parser origin across panes. Global importance averages must not conceal layer/head differences.
- Store exact prompt/generated token IDs and byte offsets, model/tokenizer/grammar revisions, sampling configuration, method configuration, termination reason, primary outcome, and raw diagnostics.
- Record parser transitions and representation-change events, with periodic checkpoints for timeline seeking. Record per-layer/head position IDs, precision, and merge provenance where available. Missing samples remain unknown, never interpolated as measurements.
- Store compact attention summaries for all supported steps and sampled detailed rows for drill-down; a full quadratic attention matrix is not a UI prerequisite.
- Trace records must distinguish measurements, derived features, and illustrative fixtures. Viewer imports replay data; they do not silently execute models or rewrite results.

Acceptance examples: find a full-KV-pass/compacted-fail pair; inspect its original prompt; step through a grammar return; select a historical token; see its then-current policy score and actual representation; reveal later attention; inspect the exact failed test. The same workflow must work for quantization and latent compaction, not only eviction.

The conversation's small illustrative viewer is a concept demo only. The UI described here is a specification; the full measured-trace application and experiment instrumentation have not yet been implemented.

## Evidence boundaries and open decisions

- PASK studies structured function calling with constrained decoding; this is not evidence of unconstrained Python/Java syntax-error rates under compression.
- CodeComp uses static program structure; its results do not establish that online GFG features add predictive information.
- Some coding-compression studies report patch-format validity or edit distance rather than program execution. Inspect metric definitions before treating reported losses as syntax or functional errors.
- An attention-recurrence result can be valuable even if the eventual best compaction mechanism remains unknown.

Still to decide: exact JSON grammar/parser and schema subset, definitions of cold/spike/horizon, constituent levels, viable-state summaries, model-method compatibility, compaction operating points, and trace sampling costs.

Possible outcomes include useful signals only on unfamiliar DSLs, signals that persist under constrained decoding, attention prediction without corresponding quality benefits, or negligible incremental information. The study should distinguish these rather than assume one.

## Sources and context

- Pingali and Bilardi, *A Graphical Model for Context-free Grammar Parsing*: supplied PDF at `/Users/tejguntuku/Library/Mobile Documents/com~apple~CloudDocs/CS_References/GraphicalModelContextFreeParsing.pdf`.
- User proposal, *Can Grammar Predict KV Importance?*: supplied PDF at `/Users/tejguntuku/TEJ/CS_Independent_Research/CFG_Aware_LLM_ROUGH.pdf`.
- [H2O](https://arxiv.org/abs/2306.14048)
- [SnapKV](https://arxiv.org/abs/2404.14469)
- [PASK](https://arxiv.org/abs/2608.28276)
- [CodeComp](https://arxiv.org/abs/2604.10235)
- [VeriCache](https://arxiv.org/abs/2605.17613)
- [CriticalKV / output perturbation analysis](https://arxiv.org/abs/2502.03805)
- [KIVI](https://arxiv.org/abs/2402.02750)
- [Fast KV Compaction via Attention Matching](https://arxiv.org/abs/2602.16284)
- [Type-Constrained Code Generation](https://doi.org/10.1145/3729274)
- [Grammar Prompting paper](https://arxiv.org/abs/2305.19234) and [code/data](https://github.com/berlino/grammar-prompting)
- [XGrammar matcher API](https://xgrammar.mlc.ai/docs/latest/api/python/grammar_matcher.html)
- [ExecRepoBench](https://execrepobench.github.io/)
- [EvalPlus](https://github.com/evalplus/evalplus)
- [MultiPL-E](https://github.com/nuprl/MultiPL-E)
- [CrossCodeEval](https://github.com/amazon-science/cceval)
- [Python official grammar (PEG)](https://docs.python.org/3/reference/grammar.html) and [Tree-sitter grammar](https://github.com/tree-sitter/tree-sitter-python/blob/master/grammar.js)
- [Java language syntax](https://docs.oracle.com/javase/specs/jls/se21/html/jls-19.html) and [Tree-sitter grammar](https://github.com/tree-sitter/tree-sitter-java/blob/master/grammar.js)
- [Tree-sitter C grammar](https://github.com/tree-sitter/tree-sitter-c/blob/master/grammar.js) and [C++ grammar](https://github.com/tree-sitter/tree-sitter-cpp/blob/master/grammar.js)
- [JSON grammar](https://www.json.org/json-en.html)
- [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
- [Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)
- [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next)
