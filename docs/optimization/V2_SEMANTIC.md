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
