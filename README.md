# JSON Schema Structured Generation

The active project studies context-aware JSON generation under rich JSON Schema
constraints: fixed structure, model-selected branches and values, and faithful
constraint enforcement. Earlier KV-cache prefetching, eviction and headroom work
is preserved in [archive/kv-cache](archive/kv-cache/).

## Start here

- [Supported features](docs/JSON_features_to_support.docx)
- [Structured-generation study](experiments/specs/structured_generation_headroom/EXPERIMENT.md)
- [24 stress schemas](experiments/specs/20261108__schema_stress_24/README.md)
- [First-attempt evaluation protocol](docs/schema_benchmark_first_attempt_experiment.md)
- [Results viewer](tools/grammar_headroom_viewer/README.md)

## Working directories

| Directory | Contents |
| --- | --- |
| `benchmarking/grammar_headroom/` | Schema generation, parsers, constraints, evaluation, analysis and tests |
| `benchmarking/setup/` | Shared schema runtime checks, model downloads, result verification and Vista sync |
| `experiments/specs/` | JSON Schema and structured-generation protocols and frozen inputs |
| `experiments/data/` | Schema corpus caches and prepared inputs |
| `experiments/results/` | Schema study results, logs and provenance |
| `docs/` | Schema project notes and shared remote-access/lifecycle instructions |
| `scripts/`, `containers/` | Schema study launchers and container configuration |
| `tools/grammar_headroom_viewer/`, `sites/json-attention-study/` | Results viewers and exported site |
| `archive/` | Inactive research, preserved without deleting its data |

Existing schema paths and experiment names are retained so imports, source
snapshots, checksums and result links keep their meaning. Earlier JSON attention
and compaction studies remain available as provenance for the schema project;
their names and historical results are not rewritten.

## Local checks

```bash
.venv-grammar/bin/python -m unittest \
  benchmarking.grammar_headroom.test_schema_stress \
  benchmarking.grammar_headroom.test_schema_stress_results \
  benchmarking.grammar_headroom.test_study_catalog \
  benchmarking.grammar_headroom.test_structured_generation_protocol \
  benchmarking.grammar_headroom.test_headroom44 \
  benchmarking.setup.test_finalize_headroom_results \
  benchmarking.setup.test_sync_to_vista
```

These are local checks and do not launch GPU jobs.
