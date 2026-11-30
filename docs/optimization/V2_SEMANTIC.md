# V2 archive and semantic sweep — 2026-11-30

Frozen local archive: `experiments/results/20261130_short_context60_v2`.
The original live cohort remains unchanged at `20261130_short_context60_comparison`.

- Captured **985/1,200 scheduled evaluations**; **215 pending** at snapshot.
- Qwen3-8B and Qwen3-14B cohorts complete; Mistral/Nemo partial. This is a versioned snapshot, not a claim the live run stopped or finished.
- `snapshot.json` contains SHA256 and byte size of every raw file. Raw files were copied with filesystem copy-on-write; they are independent files, not hard links.
- `provenance/` preserves tasks, scorer, historical rubric and sweep script. Derived website reports were excluded from the archive.
- `semantic_sweep.json` reruns the existing source-fact scorer on every completed document, independent of schema conformance. **Zero automatic semantic pass/fail/unknown dispositions changed.** No outputs were repaired or regenerated.
- Refusals, deadlines and other executions without a completed document remain unscored, not semantic failures or passes.
- `semantic_summary.md` gives all model/method/cache counts. Each cold/resident condition is reported separately.

## Automatic scores: resident ours versus baselines

Counts are pass / fail / unknown; baseline plain uses its sole uncached run.

| Model | Ours | XGrammar | Unconstrained |
|---|---|---|---|
| Qwen3-8B, complete | 6 / 29 / 25 | 23 / 29 / 8 | 33 / 20 / 7 |
| Qwen3-14B, complete | 5 / 33 / 22 | 23 / 27 / 10 | 39 / 14 / 7 |
| Mistral-7B, partial | 0 / 21 / 17 (38) | 20 / 12 / 6 (38) | 17 / 10 / 12 (39) |
| Mistral-Nemo-12B, partial | 1 / 30 / 8 (39) | 16 / 16 / 6 (38) | 27 / 7 / 5 (39) |

Incomplete model cohorts have different task counts; do not treat these as matched final comparisons.
AOT refusal explains some missing documents, but cannot explain semantic errors in completed outputs.

## Targeted source review

`source_review.json` is a separate, exact-result-hash overlay. It does not overwrite raw automatic scores. Four task families were inspected across all methods and cache settings:

- **M283:** a zero wire weight is source-supported by “no additional internal weighting wire was used.” Accept the otherwise-correct extra field. Applies equally to ours and unconstrained outputs with this issue.
- **M293:** Qwen14 ours invents `INC-1234-AB`; the drydock narrative supplies no incident reference. Mark semantic failure, even though the schema allows that optional field.
- **M319:** baseline outputs adding the source-supported edibility caution are semantically correct. Nemo ours additionally emits numerous invented property names constructed from repeated source and prompt text: semantic failure.
- **M253:** Nemo ours gets the required values but emits numerous additional keys such as repeated `STMR`, field names and answer text. These are unsupported extraction content, hence semantic failure despite schema validity.

These examples establish both scorer conservatism and real interface/model failures. They do not justify attributing every failure to prompting, AOT, or model capability. The source text for mdonigian tasks itself contains a schema and document-output instruction; schema-context omission alone does not remove that embedded upstream text.

## Next-run gate

Before a new GPU run, finish the revised deterministic budget policy and pass all target-task AOT admission checks plus production-mask adversarial valid-completion tests at admitted contexts. Include below-bound refusal tests. Sampling adversaries is regression evidence, not a formal proof of the universal contract. Preserve v2 and record all changed limits/prompt/runtime revisions under a new cohort.

## Three Qwen3-14B failures checked against exact saved model inputs

These are real extraction errors, not scorer/reference ambiguity. Exact prompts,
answers and mask diagnostics are saved in `prompt_failure_examples.json` in v2.
The source facts were present in each model call; no source truncation occurred.
The `source` wrapper happens to be empty because the entire upstream narrative is
in `request_data.task`, which is still supplied. The renderer removes the embedded
JSON schema body; upstream whole-document instructions remain inside task data,
while the system message explicitly tells the model to answer only the local question.

| Task | Source and local question | Actual answer | Finding |
|---|---|---|---|
| M319 | Source: assay was performed and positive. `/toxicity_assay_performed` menu: 0 absent, 1 present/false, 2 present/true. | `1`, yielding false. | Wrong controller choice. 465 input tokens, 4-token allowance, actual answer plus EOS fits. Mask blocked the first raw argmax and removed ~0.852 total token mass. This supports an answer-interface mismatch hypothesis; it does not prove masking caused the wrong factual answer. |
| M052 | Source explicitly says 320.0 speleothems/km. `/speleothem_density_per_km`: extract value or `{"missing":true}`. | `{"missing":true}`. | False missingness. 538 input tokens and 32-token allowance; not context or answer truncation. One raw argmax was blocked. The required factual value was in the actual prompt. |
| M120 | Source gives first material MAT-HD34/12.5mg and second MAT-FE02/3mg. Questions use `/materials_list/0/...` then `/materials_list/1/...`. | Both records use MAT-HD34/12.5mg. | Independent prompts omit the previously extracted record and an explicit second-record identity/ordinal explanation; the only disambiguation is the JSON pointer index. No raw argmax was blocked in either material-code answer or the second quantity answer, and removed mass was tiny. This is not evidence of a restrictive-mask error. |

The M120 prompts concretely show a tradeoff of making requests independent: source
availability is retained, but record grounding and previous-selection context are
lost. A generic deterministic record identity/ordinal cue is a plausible remedy;
that is a hypothesis requiring separate versioned testing, not an implemented fix.
No AOT budget change alone addresses these three failures.
