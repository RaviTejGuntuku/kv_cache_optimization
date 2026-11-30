# Offline optimization, deterministic prompt generation

User requirement,2026-11-29: automatic prompt optimization is welcome, but the deployed prompt structure MUST remain deterministic. This document records the integration design; no optimizer has yet been installed or run for this experiment.

## Contract

`render(canonical_schema, task_source, accepted_decisions, hole, template_version, chat_template_version) -> messages`

Identical inputs produce byte-identical messages. The model's answers may vary; conditional dispatch and later prompts are deterministic given those answers. Optimization can be stochastic offline. Serving never calls an optimizer or another model to rewrite a question.

Export a versioned template bundle, then use our own renderer and runtime. An optimizer's inference wrapper must not silently substitute different serialization, answer parsing, tool calls, or retry behavior.

## Frameworks worth using

| Framework | What it searches | Fit here |
|---|---|---|
| DSPy GEPA | Instruction candidates informed by scored execution traces and textual feedback; produces a selected program with saved instructions | Preferred first candidate: our traces can describe wrong choices, omitted facts, and unnecessary list entries. Restrict proposals to template text; disable code rewriting. |
| DSPy MIPROv2 | Instructions and demonstrations, using a search over candidate combinations; supports instruction-only optimization | Useful second option if we want to compare a fixed few-shot bundle with instructions alone. Demonstrations must come only from an explicitly designated training pool. |

Sources: [DSPy's GEPA documentation](https://github.com/stanfordnlp/dspy/blob/main/docs/docs/diving-deeper/gepa-in-depth.md), [DSPy's MIPROv2 documentation](https://dspy.ai/current/api/optimizers/MIPROv2/). These frameworks provide search mechanisms, not a schema-conformance guarantee or a guarantee that optimized prompts generalize.

## Search boundaries

Allowed: generic stems for each hole kind, global protocol wording, placement of descriptions/restrictions/options, and fixed training demonstrations. For example, a collection-count hole can have a dedicated “How many source-supported items belong in this collection?” stem instead of a generic field-value question. That is a general typed rule, not a task-specific patch.

Fixed: field paths, original source facts, legal alternatives and their meanings, option-to-value mapping, dependency order, schema constraints, masks, execution limits, and answer parsing. Do not optimize by hiding inconvenient source facts, deleting feasible alternatives, forcing a convenient witness, or adding retries. Schema visibility is an explicit, versioned mode.

An optimizer may not introduce benchmark IDs, reference answers, task-specific exceptions, arbitrary executable code, or instructions to ignore a constraint. Render required contract sections independently of optimized prose, so an instruction edit cannot erase them.

## Evaluation procedure

1. Finish the current frozen factorial screen. Do not splice optimized templates into its running cells.
2. Separate optimizer training, validation, and final evaluation tasks by upstream identity and related schema/source families. The original60 are development-exposed; renaming them does not make them held out.
3. Use source-reviewed semantic feedback. Preserve automated scores and review overlays separately; a grader's cardinality mistake must not teach the optimizer to discard supported facts.
4. Test candidate renderers for determinism, source preservation, stable option mapping, and unchanged enforcement. Reject any candidate with a schema-invalid successful output; do not trade conformance for semantics or speed.
5. Compare complete matched workloads, recording completion/failure, semantic quality, input/output tokens, latency, and removed mass. Sampling and mass-distribution definitions must remain comparable within each contrast.
6. Freeze the selected template text and hashes before final evaluation. Do not keep adapting it to the final suite. Stop when improvements fail to transfer, rather than assuming every residual error is a prompt defect.

The exported template bundle adds no optimization calls at serving time. Prompt construction still substitutes task-specific values into fixed compiler-selected templates.

## Current interface limitation

The experimental `json_stream` mode is a whole-document constructor frontier with forced common spans. It can sample property names, punctuation, and whitespace. It is not yet the proposed interface that injects deterministic JSON structure and samples only local value holes. Results must distinguish these designs; failures of the existing frontier do not reject the value-only prefix proposal.

Two separate implementation findings are preserved from the frozen screen: boundary whitespace can consume a very large global allowance, and multiline completed outputs exposed a JSON-lines response-framing bug. The framing repair is local commit `b22c067e2`; it is not retroactively part of the frozen GPU source.
