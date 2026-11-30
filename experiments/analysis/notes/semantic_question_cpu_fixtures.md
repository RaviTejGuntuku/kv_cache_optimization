# Actual-schema semantic question CPU fixtures

These are scripted reference-reachability checks, **not model accuracy results**. Full schemas are unchanged. References supply CPU answers only; prompt construction gets schema and original task/source, never the reference field. No GPU calls or retries.

| Task | Target field | Native question | Result |
|---|---|---|---|
| M-eval-052 | `/speleothem_density_per_km` | `OPTIONAL_VALUE` | Exact reference reachable; schema-valid |
| M-eval-262 | `/mitigation_actions` | `LIST_VALUE` | Exact reference reachable; schema-valid |
| M-eval-219 | `/dating_methods` | `LIST_VALUE` | Exact reference reachable; schema-valid |

All three targeted fields use one atomic answer. M219 retains a count for its **complex record array** (`strata_records`), outside simple-list grouping. Other residual PRESENCE/CHOICE requests are retained explicitly, not hidden.

Raw context, every actual native request, rendered question, and labeled fixture answer are saved under `experiments/results/20261130_semantic_question_cpu_fixtures/`. Reproduce with `PYTHONPATH=. .venv-structured-gen/bin/python experiments/analysis/semantic_question_fixture_audit.py --output NEW_DIRECTORY`.

## Targeted questions (actual lowering output)

### M-eval-052

```text
Does the request and source support including this optional field? Follow the requested inclusion policy; otherwise include source-supported information.
{"decision":{"path":"/speleothem_density_per_km","restrictions":{"schema":{"type":"number"},"source_schema":{"maximum":10000.0,"minimum":0.0,"type":"number"}}},"kind":"optional_value"}
Answer: The supported field value as JSON, without a wrapper (scalar or simple array, as allowed by the restrictions). If information is missing or the request excludes the field: {"missing":true}. An explicitly supported null, false, zero, or empty string or array is present; return that value itself. For an array, include every requested source-supported item. The missing sentinel is an object, distinct from the supported scalar or array.
```

### M-eval-262

```text
What is the complete list of requested source-supported values for this field?
{"decision":{"path":"/mitigation_actions","restrictions":{"schema":{"items":{"minLength":0,"type":"string"},"maxItems":16,"minItems":0,"type":"array"},"source_schema":{"items":{"type":"string"},"minItems":0,"type":"array"}}},"kind":"simple_list"}
Answer: One complete JSON array of scalar values. Include every requested source-supported item; do not answer with a count or add filler to reach a count. Follow the requested order when specified; otherwise retain source order.
```

### M-eval-219

```text
What is the complete list of requested source-supported values for this field?
{"decision":{"path":"/dating_methods","restrictions":{"schema":{"maxContains":5,"maxItems":5,"minContains":0,"minItems":1,"type":"array","uniqueItems":true},"source_schema":{"items":{"enum":["radiocarbon","argon-argon","uranium-series","biostratigraphy","paleomagnetism"],"type":"string"},"minItems":1,"type":"array","uniqueItems":true}}},"kind":"simple_list"}
Answer: One complete JSON array of scalar values. Include every requested source-supported item; do not answer with a count or add filler to reach a count. Follow the requested order when specified; otherwise retain source order.
```

## Dependency bookkeeping

A focused real-runtime test includes an optional `trigger` whose presence requires `evidence`. Returning its value makes evidence mandatory; returning the missing sentinel leaves evidence optional. Both final objects validate. No new implementation edits were needed.
