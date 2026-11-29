# Root-cause gate before implementation

Status: root-cause gate complete2026-11-29. All27 representative semantic failures
and eight rejections reviewed; full saved context/prefix audit passed. Causal
prompt hypotheses still require controlled model experiments, not assertions.

- [Per-task source review](semantic_source_review.md): all27 failures plus two passing controls.
- [Context delivery audit](context_audit.md):7,198calls/6,887handoffs, no missing source or truncation observed.
- [Eight-rejection audit](rejection_audit.md): original diagnostics, exact semantics, proposed general constructors and independent-validator separating examples.
Existing reference: ../../experiments/analysis/notes/targeted60_semantic_root_causes.md.
Frozen baseline: experiments/results/20261129_targeted60_l40s, implementation b335f04f,
Qwen3-8B, reasoning off, three timing repetitions. No new model result is claimed.

Reproducible evidence index: `semantic_failure_evidence.json`, generated with
`python -m experiments.analysis.audit_semantic_failures`. It covers all27
representative failing tasks and all28 distinct outputs for those tasks; each
entry records raw file/output/schema hashes, original/effective scores, matching
repetition/cache conditions and exact prompt/decision/mask trace pointers. Among
all60 tasks only B-kb_95_Normalized has differing output hashes (one interrupted
record and five matching completed outputs). Hashes and trace pointers verified.
Automated observations in this index are associations, not causal attribution.

## Intervention order selected by initial evidence

1. Preserve the numerical-spelling and larger-capacity fixes as separate code
   cohorts; measure whether the affected facts are recovered. Do not call M286
   fully repaired by numeric equivalence: its invented sweetener mass also needs
   source-grounded review.
2. Test continuous JSON-prefix generation against the frozen question interface.
   Before model evaluation, preserve exact string wire spellings at runtime,
   eliminate index remapping from the semantic view, and verify deterministic
   inserted spans enter KV. Retokenizing silently is not append-only continuity.
3. Test optional-field and dictionary continuation choices explicitly. Some
   Benchson cases select INCLUDE, then immediately finish an empty object; merely
   changing the presence question cannot recover those dictionary facts.
4. Compare source-aware list continuation or whole simple-list holes to an upfront
   COUNT commitment. A single wrong count currently creates multiple forced errors.
5. Keep source context constant across these experiments. Test concise nonconflicting
   question prompts as a control, not an assumed replacement for the prefix design.
   Do not combine every intervention and then attribute improvement to one of them.

Predictions: spelling/capacity fixes should repair corresponding value failures;
prefix/object-continuation changes should reduce source-fact omissions; list changes
should reduce count-amplified hallucinations. Unchanged successful controls and
schema checks must remain passing. Contradicting results trigger diagnosis, not a
weaker scorer or replacement workload. Complete the per-task and context audits
below before resuming implementation.

## Observed mechanisms and next discriminating checks

| Mechanism | Evidence | Confidence | Required test / response |
|---|---|---|---|
| Numeric spelling | M-eval-286 source1.050 cannot finish in old numeric DFA; output becomes1.050000000000001 | CPU-confirmed engine defect | Current fix b06df71f0 has CPU tests; replay all affected model cases, keep exact arithmetic |
| Extraction capacity | B-o60293 output exactly256 wire bytes; trace forces quote/EOS | Confirmed execution-policy truncation | Explicit4096 allowance in protocolv2; preserve original cohort, log forced closure; test complete source extraction |
| Missing optional facts | M-eval-052 density320.0/ions142.3 omitted, negligible mask interference; T14 similar | Observed wrong model decision, interface cause unproven | Source-aware presence stem versus continuous JSON prefix, identical source/model/settings |
| Upfront count | M-eval-262 selects7 actions from source with7 trails but3 actions, then empty filler | Observed decision amplification | Compare whole simple-list hole / incremental list termination against separate count |
| Answer framing | M-eval-176 returns field name rather than source value | Instruction-conflict hypothesis | Inspect rendered prompt; compare prefix versus cleaned hole instructions |
| Option remapping | M-eval-219 order differs from schema; indices renumber after uniqueness exclusion | Interface ambiguity hypothesis | Compare stable semantic options/direct literal values; preserve all legal alternatives |
| Scorer mismatch | T11 reasonable breakpoints scored by over-specific reference | Confirmed rubric issue | Source-grounded rubric, versioned and applied symmetrically; never rounded outputs to hide masks |
| String wire rewrite | Runtime may parse then dump escaped strings, changing sampled spelling | Code-level seam hazard | Preserve wire or explicitly supported token reconciliation; test Unicode/escapes before claiming append-only KV |
| Production preparation | M293 production numeric profile exits after188s, empty stderr; smaller profile tests pass | Cause unknown, NOT unsupported-schema evidence | Capture exit code, peak memory and numeric subdomain profiles; no compiler timeout/size rejection |

## Required audit artifact

Before new implementation, create an auditable issue table for every original
semantic failure and all eight rejections. Include task/output hash, repetition,
cache condition, original scores/adjudications, source fact, emitted value, exact
prompt/decision, mask evidence, candidate cause, confidence and next falsifiable
check. Review repeated outputs together only when their hashes match. Review the
remaining successes for scorer asymmetry and retain successful diagnostic controls.
Do not imply representative-case findings explain every failure.

## Prove the context reaches the model

At the initial input and EVERY subsequent hole record source/task/schema hashes,
rendered input and actual input token IDs (or an immutable link), effective context
length, retained token prefix, inserted/sampled tokens, truncation and cache-crop
events. Compare token IDs passed to model execution with the intended prompt.

Source can be supplied once and retained in the same sequence/KV; it need not be
textually recopied at every hole. Verify that cache reuse does not remove it, reset
sessions, duplicate conflicting instructions, mix requests or omit earlier answers.
A Python message object containing source is not proof of actual context delivery.
Test fresh versus reused KV for the SAME token sequence, not two different prompts.
Do not leak reference answers, rubric facts or expected option choices to generation.

## Root-cause exit criterion

The issue table is complete, claims are linked to raw evidence, context-delivery
checks are specified and CPU-audited where possible, and each planned change has a
prediction and regression. Model-dependent causal hypotheses may remain hypotheses
until the controlled pilot; that is not permission to assert them as proven causes.
The audit selects implementation work; no further code changes precede this gate.
