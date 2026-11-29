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
2. Frozen diagnostic slice from old60, successful controls and newly supported
   cases; compare old hole interface, continuous JSON prefix, and justified prompt
   variants. Change one mechanism at a time; log the prediction. Reasoning off.
3. Freeze chosen implementation/config, then run new60 against unconstrained,
   XGrammar and llguidance on the same Qwen3-8B revision and hardware. Verify actual
   XGrammar jump-forward and llguidance forced-token behavior in execution traces.
   XGrammar jump-forward is ON in the primary comparison (user reconfirmed
   2026-11-29); it is not an optional-off baseline or an unused API setting.
   Further models are a later extension unless explicitly authorized.
4. Retain the suite; iterate on diagnosed failures with separate code cohorts.
   Re-run targeted regressions first, full60 after meaningful verified changes.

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
