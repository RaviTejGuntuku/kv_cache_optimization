# Numeric uniqueness GPU smoke

Three development tasks, with the exact original T05 JSON Schema:

| ID | Task provenance | Purpose |
|---|---|---|
| T05 | Original benchmark prompt and schema | Whole-schema compatibility; witness-only output may omit optional tags |
| N01 | Authored extraction prompt, unchanged original schema | Include supplied fields and deduplicate tag observations in first-occurrence order |
| N02 | Authored extraction prompt, unchanged original schema | Same extraction with a value whose canonical shortest spelling is `1e3` |

N01/N02 are **not original benchmark tasks**. They supplement the fixed 24-task
suite and force the new uniqueness constructor to execute, rather than counting
an omitted optional array as evidence of successful uniqueness generation.
Scoring checks every supplied field and the complete ordered tag list. The
references stay outside model prompts. These are development tests, not held-out
accuracy estimates. Run the same task/prompt against each baseline.

N02 is intentionally a semantic-interface stress test: canonical numeric
spelling preserves the value 1000 but may affect model token probabilities.
Schema validity and exact source-value preservation must be reported separately.
