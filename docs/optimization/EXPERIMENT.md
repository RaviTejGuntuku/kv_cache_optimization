# Feature-covering extraction60 and autonomous feedback experiment

## Two distinct cohorts

- Old60: immutable regression cohort and evidence for the current semantic failures.
- New60: exactly60 source-grounded extraction tasks chosen BEFORE new comparative
  measurements for coverage of our full declared feature set, especially constraints
  not enforced by the pinned baseline implementations. No witness-only tasks.

Prefer upstream tasks and unmodified schemas. Search Benchson, mdonigian,
ExtractBench and other provenance-verifiable extraction sources. For each record
upstream URL/revision/license, original ID, source text, prompt, schema/hash and
independent source-answer rubric. Never pass reference answers to generation.
An upstream schema without an extraction task is not an upstream extraction task.
Do not silently author source narratives, rewrite schemas or relax constraints.
If natural tasks cannot cover a feature, document the search and ask about a clearly
labeled adapted/authored supplement; do not claim full natural coverage regardless.

M-eval-287 and T20 are expected structural rejections under the user-corrected
support rule. Retain them as negative controls, separate from the six newly supported
cases. Do not optimize the compiler into accepting these two cases.

## Coverage acceptance

Build a machine-readable feature matrix from the actual supported compiler grammar
and runtime operations, not a handpicked keyword list. Include value domains,
keys/object structure, field dependencies/exclusions, conditionals, alternatives,
collections/uniqueness/matching counts, static references/recursion where supported,
and annotations/formats according to actual semantics. Record interactions too.

Each task must activate its claimed constraint in the requested/source-supported
answer; keyword presence alone is insufficient. Supply a violating contrast example
for each feature claim and test independent validation. Distinguish baseline compile
rejection, accepted-but-unenforced constraint, and observed natural-model failure.
Verify gap claims against pinned XGrammar/llguidance versions. Report all coverage
holes rather than padding60with easy tasks and declaring full coverage.
Freeze the manifest/rubrics before results. Include simpler controls and rich
extraction tasks; do not choose based on measured wins. Development reuse makes
this a development-exposed suite, not an unseen generalization test.

## Sequence and knobs

1. CPU context/mask/artifact and structural regression checks after root-cause gate.
2. Initial GPU experiments run OUR IMPLEMENTATION ONLY. Use the frozen old60
   diagnostic slice, successful controls and newly supported cases. Assess fixes,
   continuous JSON prefix and justified prompt variants against saved old-ours and
   saved baseline outputs; do not rerun unchanged baselines or old-ours just to
   recreate available evidence. Change one mechanism at a time; reasoning off.
3. Expand ours-only evaluation to old60 after the diagnostic improvements hold.
   Report paired task transitions (repaired failures, persistent failures, regressions),
   semantic/schema/joint success and all existing instrumentation. Use historical
   XGrammar, llguidance and unconstrained correctness as reference points on EXACTLY
   matching tasks/model/settings; historical latency is not a matched timing claim.
4. Advance to a fresh comparison only after measured semantic improvement over
   old-ours on the matched cohort and no known schema/completion regressions on
   previously supported cases. Report remaining gap to historical XGrammar; beating
   every baseline is not required to start the fair comparison. Newly supported
   cases are reported separately from improvements on common accepted cases.
5. Freeze the improved implementation and run the primary fresh comparison:
   OURS versus XGRAMMAR with jump-forward ON and any_order=False, same model,
   hardware and execution settings. Verify forced spans actually execute. Retain
   cold/resident/disk timings and all correctness/mass/memory measurements. Do not
   spend initial GPU time on fresh llguidance/unconstrained reruns; their existing
   results remain labeled historical references. Extra baseline/model sweeps are
   later extensions, not prerequisites for the improvement loop.
6. Apply the same staged process to new60: ours-only diagnostic evaluation first,
   then the fresh two-system comparison. New tasks without matching historical
   outputs have NO historical baseline result; do not transplant scores from old60.
   Keep new60 frozen and use separate implementation cohorts for further iterations.

No document retries. Three same-seed timing repetitions for final comparisons;
these estimate timing variation, not three independent semantic trials. Report
per-repetition outcomes and disagreements, not best-of-three. Begin with one pilot
repetition. New paid sessions require specific approval and a measured runtime
estimate. Use declared per-task limits consistently; five-minute initial ceiling
unless existing evidence warrants a documented revision. Repetitive nontermination
is not a reason for unchanged reruns. Limit changes create separate labeled results.

## Measurements

| Dimension | Required measurements |
|---|---|
| Quality | Source-grounded semantic pass/fail/uncertain, fact omissions/hallucinations/value errors; schema validity separately; joint success |
| Outcomes | Compile rejection, preparation/link/load error, runtime error, missing/invalid JSON, schema violation, context/token/time limit, completed result |
| Timing | Compile, tokenize/link, disk read/deserialization, generator setup, first prefill, subsequent inserted-span prefill, sampled decode, mask/accept work, full output time; validation/scoring separately |
| Reuse | Cold preparation, resident immutable artifact, disk-loaded artifact; fresh document KV, preserved within-document KV; fresh mutable matcher per document |
| Tokens/masks | Sampled, forced, inserted and prefill tokens; per-token removed mass and blocked argmax/top-token evidence; completion forcing; no invented mass on skipped forward steps |
| Memory | Compiler and generator peak/incremental memory, serialized artifact bytes and resident artifact cost; model/KV memory separately |
| Trace | Actual prompts/input IDs, source hashes, decisions, prefixes, masks or reproducible mask-state links, final/raw outputs and stop reasons |

Timers for baselines start at comparable lifecycle boundaries, including available
cached compilation. No blanket exclusion of llguidance because its cache differs.
Diagnostic overhead must be reported; use a separate timing lane if intrusive.
Persist package/model/tokenizer/compiler revisions, execution policies, schema hashes,
hardware, sampling, threads, seeds and cache settings. Sync raw GPU data to Mac
before deriving analysis; retain all scheduled outcomes.

## Optimization and presentation

Primary objective: improve semantic validity without conformance/completion
regressions. Do not gain apparent speed or fewer tokens by omitting source facts.
Investigate each remaining failure; allow residual genuine model errors in reports
but do not relabel unresolved harness defects as model failures. Scorer changes
require source evidence, versioning and symmetric application to every method.

Website: inspect source/schema, outputs, factual and schema errors, actual model
context and decisions. Show per-system outcome counts, semantic/schema/joint success,
paired per-task cold/resident/disk latency, uncertainty/ranges, mask-mass summaries,
and artifact/memory breakdowns. Disclose matched-success denominators and also show
all-task outcomes so failures cannot disappear from a latency chart.

## Baseline-guided semantic diagnosis

User instruction: use historical unconstrained Qwen and XGrammar semantic
correctness as the primary reference controls. If either produces the correct
source facts while ours fails, prioritize our prompt/interface/mask/forced-prefix
handoff. Do not dismiss that difference as lack of model intelligence.
If both fail the same fact, label likely model/task difficulty; this is a diagnostic
hypothesis, not proof that our implementation is bug-free. Source text determines
factual truth, not a baseline output by itself. Preserve scorer ambiguity and
output-hash-bound reviews. Verify any apparent new success against the source.

Keep the full current60 cohort immutable while diagnosing. Fixes learned from its
outputs create a separately labeled implementation cohort; they are not hidden
retries, and do not replace the original outcomes.
