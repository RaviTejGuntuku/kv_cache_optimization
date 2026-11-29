Combined outcomes after continuation

528 unique original attempts (176 per system). Replace exactly 53 incomplete
original outcomes with the independently scored full follow-up outcomes.
The separate three-request pilot is excluded. Every plotted raw input record
was checked against its run artifact inventory SHA-256 before aggregation.

The 48 remaining timeouts received five additional minutes without a new-token
cap. Timeout mechanisms retain the initial prefix diagnosis; only-whitespace
persistence was directly checked for all 24 whitespace cases. A finite timeout
does not establish nontermination. Completed schema-invalid outputs are separate
from JSON/framing failures. Schema rejection is a coverage category.

Follow-up used fresh recorded seeds and different GPU hardware; original RNG
states were unavailable. No new generation or GPU measurements were performed
for these figures. Counts pool four models and 44 schemas per system. Schema
validity follows the existing scorer (format assertions disabled).

Reproduce from the repository root:
.venv-structured-gen/bin/python -m benchmarking.grammar_headroom.plot_continuation_outcomes --source experiments/results/20261112T203524Z__structured_generation_headroom_full --followup experiments/results/20261113T180247Z__schema_continuations_full

Per-model figures use the same combined records, with 44 unique schemas in
each model/system group. Model-level outcome and taxonomy counts are asserted
to sum exactly to the corresponding aggregate counts. per_model_summary.json
contains all plotted counts; attempts.csv now includes model and task IDs.
