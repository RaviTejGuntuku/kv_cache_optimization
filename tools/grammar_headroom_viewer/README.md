# Grammar headroom trace viewer

Serve verified local exports from the repository root, then open http://127.0.0.1:8766:

```bash
.venv-grammar/bin/python -m benchmarking.grammar_headroom.serve --data experiments/results/20261013T141715Z__json_schema_headroom_pilot/analysis --port 8766
```

The loopback server serves local artifacts without uploading them. Self-contained bundles can also be loaded through `index.html`; bundles with `trace_url` references require the server. The **Outcome plots** tab shows five categories with count/percentage selection, line toggles, exact values, and a prompt-length-band filter. The **Decode explorer** places Previous, Next, Reset, a scrubber, and Play/Pause at 1/2/5/10 steps per second beside the generated JSON. Playback pauses on task/run changes and stops at the final token. Click a text span or production to highlight its grammar role. Green productions are active; yellow marks the selected production. Inspect eviction groups by layer and expand original positions to see token text. The compact panels and transport controls take inspiration from `CS378H_SIMPL/gfg-viz.html`.

This is a **measured-trace viewer**, not an experiment runner. The completed pilot compares full KV, random eviction, and H2O on four complete JSONSchemaBench tasks (34 GPU generations and 10 reused unpressured controls). PASK and CFG/attention probing are out of scope. Other headroom studies measure different systems and cannot be loaded as generation/eviction traces.

Plots use the intersection of tasks with scored runs at every plotted condition: unrun or infrastructure-failed conditions never become zero accuracy. The x-axis is MAX_CTX as a memory-budget reference; target eviction is one minus preservation. Actual prompt length and removed fractions remain distinct. Full-KV/context aliases and unpressured controls do not create independent evidence. Coincident lines overlap; use line toggles or exact values. The detailed matrix retains available-case denominators for each band, which may differ from the matched-cohort curves in a partial study.

Generate standalone PNG/PDF figures from the same JS aggregation with Node and Matplotlib available:

```bash
.venv-grammar/bin/python -m benchmarking.grammar_headroom.plot_outcomes --analysis experiments/results/20261013T141715Z__json_schema_headroom_pilot/analysis
```

The figures and their `outcome-curves.json` source are written to the local analysis directory. The dashboard download links refer to the all-task export even when the interactive plots are filtered.

## Context/preservation summary

The overview groups scores and all five primary outcomes by benchmark, decoding mode, policy, configured context limit, and preservation fraction. Infrastructure failures and pending records are outside the accuracy denominator. Load only one model revision and decoding configuration at a time. Every measured run needs a unique `run_id` and `parameters`:

```json
{"context_limit":8192,"preservation_fraction":0.5,"decoding_mode":"unconstrained","model_revision":"pinned-sha","evaluation_revision":"pinned-evaluator","seed":0,"prompt_sha256":"exact-tokenized-input-hash","decoding_settings_sha256":"pinned-settings-hash"}
```

Full KV uses preservation 1.0. Other fractions are the byte cap divided by full-KV bytes at the configured context limit, not an assertion that this fraction of every short sequence was evicted. Record realized KV bytes and token removals separately. Valid scored `outcome` values are `generation_cut_off`, `output_contract_failure`, `syntactic_failure`, `wrong_result`, and `pass`; use `infrastructure_failure` for unscorable runs. Baseline transitions require exactly one full-KV result with matching task, context limit, prompt hash, model/evaluator revisions, seed, decoding settings, and decoding mode. Runs without parameters remain inspectable but are omitted from the overview.

Run aggregation checks with `node tools/grammar_headroom_viewer/test_summary.cjs`. These checks use synthetic fixtures, not GPU measurements.

## Trace contract

Each file contains one task or `{ "tasks": [task, ...] }`. The minimum fields are `benchmark`, `task_id`, and `runs`. To populate every pane, record the following:

```json
{
  "benchmark": "JSONSchemaBench",
  "task_id": "pinned-schema-id",
  "language": "JSON",
  "input": "exact prompt, including the schema",
  "grammar": {
    "source": "RFC 8259; parser/version/start rule recorded by the runner",
    "productions": [{"id": "object", "rule": "object -> { members? }"}]
  },
  "runs": [{
    "run_id": "full-kv-seed-0",
    "policy": "full_kv",
    "output": "{\"ok\":true}",
    "outcome": "pass",
    "scores": {"json_validity": true, "schema_compliance": true},
    "diagnostic": "validator result or failure detail",
    "steps": [{
      "step": 1,
      "token": "{",
      "prefix": "{",
      "parse_status": "viable_incomplete",
      "lexeme": "{ / begin-object",
      "active_productions": ["object"],
      "open_constituents": ["object"],
      "first_invalid_position": null,
      "spans": [{"start": 0, "end": 1, "production_ids": ["object"]}],
      "retained_kv_bytes": 123456,
      "kv_byte_cap": null,
      "evictions": []
    }]
  }]
}
```

`steps` must include **every observed decode step**, in order. `prefix` is the exact cumulative raw assistant output after that step, not a sanitized JSON substring. `spans` refer to Unicode code-point offsets in that prefix, `[start, end)`. Overlapping spans are allowed for nested productions. A production ID must name a rule in `grammar.productions`. `active_productions` and `open_constituents` are derived only from the observed prefix; a parser must preserve ambiguity instead of consulting future output. `parse_status` should distinguish `viable_incomplete`, `complete`, `dead`, and `lexically_pending`. If no eviction happened at a measured step, record `"evictions": []`; omit the field only when eviction events were not measured. An eviction row records `action`, `layer`, `kv_head`, `position`, `bytes`, and optionally `score`. Record the actual retained bytes, not just a target percentage. A prefill eviction can be represented as step `0`, with the empty output prefix.

For JSONSchemaBench, record the pinned schema ID, schema/validator draft, exact input, and raw validator diagnostic. JSON syntax productions and schema constraints are separate: the RFC 8259 grammar supplies `grammar.productions`; the independent schema validator supplies `schema_compliance`. A schema violation is a wrong result with `schema_violation` diagnostic, while malformed JSON is a syntactic failure. A generation cutoff and a prose/code-fence output-contract failure should be distinct outcomes.

For Python and Java tasks, the runner must record the exact grammar/parser version and start rule for the assembled file or fragment. The viewer does not pretend that Python's official PEG grammar is a CFG. If a CFG-compatible mapping is unavailable, report production mapping as unmeasured. Similarly, a final AST alone cannot justify claiming a production was active at an earlier prefix.

## Study scores and failure modes

The first JSON cohort has two primary accuracy scores: **JSON validity** (`json_validity`) and **schema compliance** (`schema_compliance`). A task passes only if the complete raw output satisfies both. Report full-KV and each eviction policy at measured KV bytes, plus paired pass-to-fail and fail-to-pass transitions. Count cutoff, output-contract failure, malformed JSON, schema violation, and infrastructure failure separately. Schema-only generation has no independent answer-value oracle, so it cannot establish factual accuracy.

The broader draft also names HumanEval+ (Python execution control), ExecRepoBench (repository infill), and MultiPL-E Java (language replication). Long Code Arena is conditional pending evaluator and length audits. Their execution/test scores may be included in `scores`, but they are not part of the narrowed JSON-validity claim.

## Continuation follow-up results

The catalog server also serves http://127.0.0.1:8771/continuations, linked from
the main study navigation. It replaces the 53 original cutoff outcomes with
the full follow-up outcomes, keeping one record per original attempt.

Start from the repository root:

```bash
.venv-structured-gen/bin/python -m benchmarking.grammar_headroom.serve_followup --catalog --data experiments/results --port 8771
```

Direct sections: `#reasoning`, `#matched-valid`, `#matched-invalid`, and
`#figures`. Open a schema using `#schema=benchmark-control-12`; optionally add
`&model=Qwen%2FQwen3-8B` for a three-mode comparison of one model. Schema
inspectors show the exact original schema, completed or partial outputs,
original and additional reasoning, validation errors, and added-token counts.
Raw inputs are checked against their inventories before serving. The API and
artifact routes are read-only and restricted to the two named runs and a fixed
artifact allowlist. No GPU replay or new generation is performed.

Failure-mode deep links on `/continuations` use `#failure=unfinished`,
`#failure=final-timeout`, `#failure=reasoning-timeout`,
`#failure=invalid-constrained`, `#failure=unsupported`,
`#failure=json-invalid`, and `#failure=invalid-unconstrained`.
`#failure=original-budget` separately shows the 53 historical token-budget
cutoffs with their updated outcomes; it is not a current-failure count.
The failure browser can filter by model and decoder and opens each original
schema with outputs, validator diagnostics, rejection reasons and compiler
warnings. The schema selector now includes all 44 schemas.

## Compiler comparison (26 November)

`http://127.0.0.1:8771/gpu-comparison` serves the frozen 30-task GPU comparison,
including exact schemas, requests, reference/negative fixtures, scored outputs,
errors, and recorded model handoffs. Deep links use `#task=D17&system=xgrammar`.
Only the capped, vocabulary-corrected JSONformer run contributes scored results.
The page's history section compares actual schema contents against the original
44-schema study and the separate S01–S14 diagnostics; it does not equate the new
suite with a rerun of earlier failures. Source: `gpu_comparison_view.py` and the
committed `pilot_20261126_gpu30` artifacts. No GPU is required to serve the page.
