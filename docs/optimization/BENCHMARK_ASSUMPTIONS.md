# Benchmark assumptions and evidence hierarchy

User direction, 2026-11-29: investigate tasks, prompts, implementation and learned behavior; do not assume the reference or a successful baseline is unquestionable ground truth. The running scalar-map cohort remains frozen.

## Verified checks

All60 frozen references pass independent Draft202012Validator validation against the selected schemas (format treated as annotation). This establishes schema consistency only, not factual correctness, unique interpretations, or complete scoring coverage.

The [mdonigian dataset card](https://huggingface.co/datasets/mdonigian/json-schema-compliance-benchmark) describes schema validation as its primary deterministic metric, with separate reference-based LLM judging for semantic accuracy. Its examples are synthetic and schema metadata is deliberately stripped. Thus schema-valid reference outputs are not an independently human-established semantic oracle, and terse schema fields may be intentionally underspecified. These are upstream documentation claims, not verified contamination guarantees for our models. Our selected records are pinned to revision0435570007cd6f06b2775021d23d8547e2eb6e3a; current online documentation may evolve independently.

## Concrete interpretation hazards in the frozen tasks

- **M219:** source says “Field notes reference C12.” The `notes_ref` minimum length makes the bare identifier insufficient, while the complete sentence is valid. This task requires a schema-aware representation decision as well as extraction. Instruction-contaminated prose remains a factual failure; a supported expanded phrase is acceptable. Do not remove the length constraint to make the task easier.
- **M262:** waterbar installation and recontouring can be one compound list entry or two independently stated actions. The reference uses one entry. Without a mandated segmentation rule, exact array equality is too strict. Retain coverage of the requested actions and reject invented actions/filler.
- **M462:** the keyword-named string field `required` has no clear domain description selecting one particular phrase. A reference phrase is not enough to uniquely establish its intended meaning. The existing source adjudication discloses this ambiguity rather than claiming the model discovered a unique gold answer.
- **M253:** the source explicitly specifies precision mode and42.5mm. Selecting the opposite controller is a clear factual mismatch, not a reference paraphrase issue. Ambiguity review must not erase such failures.

These examples are not reasons to remove difficult cases after observing outcomes. Preserve all results and apply declared interpretation criteria to every system.

## Attribution and stopping

1. Read task instructions, source, original schema and reference independently. Record missing evidence, contradictory requirements and underspecified representations.
2. Check the actual delivered context and local choice meaning. Demonstrate that a source-correct answer remains reachable under the masks and execution limits.
3. Compare matching baselines as evidence of another successful interface, not as an oracle. On the source-reviewed first semantic-question run,13 of22 failures have a passing XGrammar or plain output; nine do not.
4. Test a bounded number of evidence-selected interface alternatives. Preserve successes and regressions, task provenance, no-retry behavior and schema constraints.
5. If semantic improvement stops, report residual learned-generation errors under the tested interfaces. Do not claim irreducible model incapacity without further evidence; do not tune indefinitely chasing perfect extraction.

Schema conformance is independent and remains the first-class invariant. A semantic rubric may accept a paraphrase while schema validation rejects its structure; report both outcomes, never override validation.

Related audits: [task quality](EXTRACTION_TASK_QUALITY_AUDIT.md), [residual traces](SEMANTIC_RESIDUAL_TRIAGE.md), [research](SEMANTIC_INTERFACE_RESEARCH.md). These documents may identify future experiments; none changes the active GPU cohort.
