# Frozen schema–JSON study cohort

Prepared locally before GPU generation. No GPU measurements are implied.

## Selected tasks

| Tier | Source task | Band | Witness tokens | Adapted |
|---|---|---|---:|---|
| core | JSONSchemaBench-o31293 | short | 13 | native schema |
| core | JSONSchemaBench-o43295 | short | 4 | native schema |
| core | JSONSchemaBench-o63999-array | medium | 903 | fixed-cardinality array |
| core | JSONSchemaBench-o69520-array | long | 2407 | fixed-cardinality array |
| core | JSONSchemaBench-o90404-array | medium | 900 | fixed-cardinality array |
| core | JSONSchemaBench-o68300-array | long | 2402 | fixed-cardinality array |
| core | SchemaBench-AbsaOSS_ScAPI_before.schema.json-array | long | 2402 | fixed-cardinality array |
| core | SchemaBench-escape-447-array | medium | 1052 | fixed-cardinality array |
| extension | JSONSchemaBench-o35775 | short | 9 | native schema |
| extension | JSONSchemaBench-o37092-array | medium | 903 | fixed-cardinality array |
| extension | SchemaBench-2lambda123_cobalt_sandbox_sabi-v13.schema.json | short | 166 | native schema |
| extension | SchemaBench-escape-162-array | long | 2439 | fixed-cardinality array |

Medium/long cases are controlled array extensions. They are not native benchmark scores.
Complex Schema candidates came from 12 deterministically selected files in the first 50 public Drive listings; this is not uniform corpus sampling.
The frozen JSON files contain source URLs, original schemas, adaptations, validated witnesses, pinned model revisions, and exact tokenized prompts.

## Execution

Use the maintained RunPod lifecycle guard; obtain session-specific authorization before provisioning. Keep it enabled.

Remote pilot entry point (absolute deadline and unique run ID supplied by the session):

```sh
JSON_HEADROOM_STUDY=experiments/specs/grammar_aware_compaction_headroom/schema-json-study \
JSON_HEADROOM_PHASE=pilot \
JSON_HEADROOM_RUN_ID=<run-id> \
JSON_HEADROOM_DEADLINE=<unix-deadline-within-30-minutes> \
bash scripts/run_json_headroom_on_runpod.sh
```

Sync raw artifacts to the Mac, then run:

```sh
python -m benchmarking.grammar_headroom.assess_pilot --pilot-dir experiments/results/<run-id>/pilot
python -m benchmarking.grammar_headroom.export_study --run-dir experiments/results/<run-id>/pilot --output experiments/results/<run-id>/pilot/analysis
```

Only admit `core` after the pilot functionality gate and projected runtime pass. Run `extension` only if the remaining time permits all model comparisons. Models execute sequentially.
Per-case wall-clock limits are 120/240/420 seconds for short/medium/long core tasks and 60/120/180 seconds for the pilot. They censor unfinished cases; they are not token ceilings.
Pilot uses one native short and one adapted long case per model, FULL/FIFO/H2O at P+512 (18 nominal cells, including reusable unpressured controls).
Mac-side `watch_study --run-id ... --phase ... --stop-at ...` syncs and exports each completed phase; it does not authorize or automatically launch the full study.

## Current limitations

JSON production spans are generic syntax annotations. Schema diagnostics are retrospective, not an exact incremental schema parser.
The frozen cohort excludes general schema features for which this preparation could not construct a validated witness. Interpret the small sample accordingly.
