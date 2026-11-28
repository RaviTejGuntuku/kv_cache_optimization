# Supplemental GPU smoke tasks prepared at v26

The next run must use matching v31 compiler/runtime binaries. The original three tasks
and saved v26 CPU evidence remain unchanged; D17 and D14 were added at v27. No v27/v28/v29/v30/v31 GPU run
is claimed.

These **five unchanged whole corpus schemas and one extracted subschema**
supplement the unchanged primary 24 tasks (30 tasks in total). The prompts and reference fixtures here are **authored**,
not original benchmark semantic tasks. The upstream-record fields are explicitly
labeled frozen schema snapshots, not full original upstream records. The five whole
schemas match D13/D14/D15/D17/D19 in the frozen development manifest exactly.
D12-core-fields is explicitly labeled `extracted_subschema`: its source pointer,
parent snapshot hash and inherited Draft-07 dialect are checked by the loader.
It does not count as acceptance of whole D12.

| Task | Schema provenance | Authored request |
|---|---|---|
| D13 | JSONSchemaBench `Github_trivial/o64859` | Extract running-job progress and common builder fields |
| D14 | JSONSchemaBench `Github_hard/o84205` | Extract a DataPackage with licenses, contributors, resource hash and media type |
| D15 | JSONSchemaBench `Github_medium/o19022` | Construct a two-position GeoJSON LineString |
| D17 | JSONSchemaBench `Github_easy/o69958` | Extract a three-level engine/dependency installation report |
| D19 | SchemaBench STAC extension | Assemble metadata and both matching/nonmatching extension URLs |
| D12-core-fields | Extracted D12 core_fields array, plus inherited dialect | Generate two institution identifier fields and one nonmatching notes field |

`cpu-probes.json` retains the original v26 native probes for D13/D15/D19.
[D17 probes](../../experiments/results/pilot_20261126_recursive_generation/d17-cpu-probes.json)
record the new nested valid/invalid fixtures on v27. The independent dialect-specific validators also check
all fixtures when loading the manifest. No reference instance is supplied to the
learned provider. Semantic rubrics are not yet scored; schema conformance is the
gate. This is development feedback, not held-out benchmark evidence.

[D14 probes](../../experiments/results/pilot_20261126_unicode_regex/d14-cpu-probes.json)
exercise 58 handoffs for the valid fixture and reject invalid hash/media-type values.

## Local preflight

Before GPU model loading, run compilation and native fixture probes:

```sh
python -m implementation.preflight_tasks --manifest docs/benchmark_contract_tasks/tasks.json --output /tmp/primary-preflight.json --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}'
python -m implementation.preflight_tasks --manifest docs/v26_corpus_smoke/tasks.json --output /tmp/supplemental-preflight.json --numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}'
```

Both commands must succeed. Manifest loading requires an explicit target outcome;
no missing outcome is inferred. These are CPU readiness checks, not model results.

## GPU run specification

Use the pinned Qwen3-8B revision
`b968826d9c46dd6066d109eabc6255188de91218`, greedy decoding, reasoning disabled,
2048 generated tokens per document, 8192 output bytes, no retries, and the
conformance-only completion policy. Numeric profile: 16 significant digits,
orders -12 through 12. Run serially for correctness; do not infer serving
throughput from this diagnostic harness.

On the authorized GPU host, after building the frozen OCaml/C++ source and
passing CPU smoke tests, run the existing `implementation.live_comparison` CLI
with systems `ours_local_masks plain xgrammar xgrammar_any_order llguidance`.
First use the default primary manifest, then use
`--manifest docs/v26_corpus_smoke/tasks.json`. Both commands need:

```text
--model Qwen/Qwen3-8B
--revision b968826d9c46dd6066d109eabc6255188de91218
--conformance-only --max-tokens 2048
--vocabulary <byte-vocabulary.json exported from the pinned tokenizer>
--numeric-profile '{"significant_digits":16,"min_order":-12,"max_order":12}'
--output <a fresh remote output file>
```

Export byte vocabulary with `python -m implementation.tokenizer_bytes <pinned-tokenizer-directory> --output <byte-vocabulary.json>`.

Set SCHEMA_RUNTIME to the newly built Linux v31 runtime. Keep baseline versions
pinned and record model/package/binary identities. Preserve raw responses and
failures on the GPU host, sync to the Mac, and only then analyze. Keep primary, unchanged supplemental, and extracted-subschema results separate. A baseline passing a task is reported as passing;
unsupported mask semantics do not automatically imply failed model output.

A new RunPod billed session requires its own explicit approval; the previous
session is stopped. Keep the maintained lifecycle guard enabled.
