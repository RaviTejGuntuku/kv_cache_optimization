# Strongest saved prompt version: evidence and residual failures

Audit date: 2026-12-01. This note identifies comparable results, not a global
ranking across different task sets, models or adjudication protocols.

## Which result is strongest?

The strongest completed **source-reviewed original60** confirmation is the
unchanged typed seed, schema omitted, sequential semantic questions, Qwen3-8B,
reasoning off, greedy decoding:

`experiments/results/20261130_prompt_gepa/original60-hidden-seed-qwen8`

- 60 records, 58 schema-valid documents, 2 declared compiler-policy rejections.
- Automatic optimizer score: 32 pass, 18 fail, 8 unresolved, 2 no-document.
- Exact-output source review: **38 pass, 19 fail, 1 unresolved, 2 no-document**.
- The seed won the recorded GEPA search; this is not evidence that auto-optimization
  improved the prompt. The full60 empty-instruction control has only31 records and
  is not eligible as a completed full-suite comparison. Twelve-task screens must
  not be ranked as if they cover60 tasks.
- Data: `documents/00001..00060/result.json`, `manifest.json`, `source_review.json`,
  `vocabulary.json`. Use `optimizer_semantic` for automatic scoring: the raw
  `semantic_score` member in this cohort is a placeholder string.

The **different feature60 suite** has its strongest observed earlier interface
rather than v2: automatic resident semantic passes are Qwen14 33/60, Qwen8 26/60,
Mistral7 14/60, Nemo12 8/60. These are not directly comparable to38 reviewed passes
on original60. The raw feature60 root is `20261130_feature60_comparison`; the
sequential typed-template hash is
`5d7839d99f8a77970e2170d9f2a9fc8ffe78d097479d1f948343abc9a94b5030`.

## Historical baseline controls for original60

Use exactly one fixed representative: repetition2, resident results under
`experiments/results/20261129_targeted60_l40s/shard-*/rep-2/evaluations/`.
Files are `{task_id}__xgrammar_ordered__resident.json` and
`{task_id}__unconstrained__resident.json`. Old ours can be shown separately.

These are Qwen3-8B, same model revision and reasoning off, but sampled decoding
(temperature0.6, top_p0.95, top_k20), versus the newer seed's greedy decoding.
Therefore label them **historical controls**, not a matched causal/timing experiment.
For all five examples below, actual schema and original_input objects compare equal
between the winner and historical XGrammar. Do not borrow these controls for
unrelated feature60 identities or describe all differences as prompt-caused.

## Concrete residual errors in the strongest original60 version

| Task | Winner document | Best ours | Historical XGrammar | Historical plain | Evidence/mechanism |
|---|---|---|---|---|---|
| M-eval-179 | 00009 | `coupe_designation: "coupe_designation"` | `"A-47"` | `"A-47"` | First hole copies a field label instead of the source identifier. One raw argmax blocked; answer-format confusion is plausible, not proven. |
| M-eval-364 | 00007 | Omits `odor_profile` | `"mild anise scent"` | `"mild anise scent"` | Call8 answers missing despite explicit source fact. Zero blocked argmax, mean removed mass~7.62e-6. Full sequential history is present. |
| B-kb_451_Normalized | 00027 | Frontend `servicePort: "80"` | `"http"` | `"http"` | Call10 follows accepted serviceName frontend, has a schema description and full history. Zero blocked argmax, mean removed mass~1.43e-7. This cannot be explained simply by absent descriptions/history. |
| B-kb_97_Normalized | 00053 | `nonResourceURLs: ["healthz","metrics"]` | Leading slashes retained | Leading slashes retained | Call47 returns list with slashes removed; zero blocked argmax, mean removed mass~3.12e-6. Other representation questions are not the failure basis. |
| M-eval-219 | 00032 | `C12”` followed by repetitive literal `</think>` inside string | `"C12 field notes reference"` | `"C12"` | Schema requires minLength10. Plain is semantically faithful here but schema-invalid. XGrammar provides a longer source-grounded phrase; ours takes a bad schema-valid continuation. Do not weaken the schema to make this pass. |

Counts and verdicts remain independent: a correct field in a baseline is not a
claim its entire document passes. These are **residual failures against controls**,
not necessarily regressions relative to the immediately preceding ours version.
M219's detailed token-mask causal sequence is recorded for the seed search in
GEPA_SEARCH_REVIEW.md; the original60 confirmation reproduces the malformed content.

## Positive controls and improvements

- Original60 M052 document00030 extracts density320.0 correctly; both historical
  baselines also do so. Current v2 feature60 omission is not an inherent inability
  to answer that field without a description.
- Original60 B159 document00056 preserves app label, annotation, and explicit
  `podInfoOnMount:false`. The earlier targeted60 ours failure omitted those facts.
  The winner's annotation key differs from the reference, but the source did not
  prescribe a key; the source review correctly accepts it.
- Earlier feature60 M120 correctly distinguishes the second material; v2 duplicates
  the first. This is a separate same-workload regression, covered in
  PROMPT_REGRESSIONS_V2.md and the earlier/v2 review selector.

## What the evidence supports

1. Restoring sequential context may repair v2 regressions, but cannot eliminate
   all errors: M364/B451/B97 fail even with the sequential seed.
2. Description availability is not a sufficient explanation: B451 includes one.
3. Several residual errors are unmasked model choices, so stronger masking is not
   a semantic remedy. Source copying, missingness and record grounding need
   separate interface experiments.
4. Constraint-induced bad continuations also exist (M219); distinguish them from
   unmasked semantic errors rather than applying one explanation to everything.
5. Highest recorded reviewed score is still imperfect; keep exact-source review,
   automatic scores, schema validity and unresolved/no-document outcomes visible.

## Actual earlier-ours field changes on the same examples

Historical ours uses the same fixed repetition2/resident files and sampled
configuration described above. This is observational before/after, not an isolated
prompt ablation. A field regression can occur even when the earlier whole document
was already scored fail.

| Task/field | Historical ours | Best-reviewed seed | Interpretation |
|---|---|---|---|
| M179 coupe_designation | `" Coupe A-47"` | `"coupe_designation"` | Source identifier retained previously (with extra label/space), now replaced by field name. Other earlier numeric errors existed. |
| M364 odor_profile | `"mild anise"` | Omitted | Genuine source-fact omission regression; earlier automatic whole-document score was unresolved. |
| M219 notes_ref | `"C12 notes reference"` | Repetitive malformed content after C12 | Field-level regression; earlier whole-document score already failed for other facts. |
| B451 frontend port | Omitted | `"80"` | Changed error, not loss of a previously correct frontend port. |
| B97 nonResourceURLs | `["/healthz","/metrics"]` | `["healthz","metrics"]` | Identifier-copying regression despite earlier whole-document failures elsewhere. |
| B159 labels/annotations/false flag | Empty maps and omitted flag | Source-supported maps and `false` | Concrete improvement; source review accepts the unspecified annotation key. |
