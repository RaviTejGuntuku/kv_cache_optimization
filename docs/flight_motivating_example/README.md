# Flight motivating example: verified live GPU comparison

## Completed December 9 live comparison

The unchanged flight task ran on pinned Qwen3-8B with strict deterministic BF16 decoding on a dedicated RTX4090. **Both unconstrained and XGrammar returned the forbidden flightId alongside offerId; SchemaMason returned valid rebooking JSON.** Primary run `20261209T175344Z-72de8eee`; raw artifacts are synced and SHA-256 verified. See [results](../../experiments/results/schemamason-live-demo-20261209/RESULTS.md), [DEMO.md](../../DEMO.md), and the live UI at http://127.0.0.1:8788.

## Earlier preparation notes (superseded)


The flight task matches the presentation's customer request, customer/flight state,
and schema. The reference is schema-valid. No new GPU was provisioned or model
inference run for this task in this session.

## Launch blocker

RunPod's API is reachable. The maintained guard's `--resolve-ssh` failed while
writing `/Users/tejguntuku/.runpod_idle_guard/json-schema-short-context60-a-20261130.state`
with `Operation not permitted`. The dry-run also could not write its log. The
launchd job is loaded at 300-second intervals but reports last exit code 1.
The session needs write access to the configured guard directory before guarded
provisioning can proceed. The guard was not disabled or redirected.

The user authorized a new RunPod session for this comparison. Intended model:
Qwen/Qwen3-8B, BF16, greedy, seed 0, strict determinism, no reasoning, no retries.
Plan one suitable GPU for up to one hour including setup; GPU and live hourly
price remain unselected and must be reported before provisioning.

## Execute after guarded provisioning and GPU smoke pass

From the deployed repository root on the pod, prepare a fresh input directory:

```sh
python docs/flight_motivating_example/prepare_inputs.py /workspace/flight-comparison-inputs
```

Use the existing runner with these arguments, supplying the approved session's
Unix deadline and deployed source revision:

```sh
python -m implementation.prompt_optimization_tacc \
  --stage compare --model Qwen/Qwen3-8B \
  --output /workspace/flight-comparison-results \
  --tasks /workspace/flight-comparison-inputs/tasks.json \
  --split /workspace/flight-comparison-inputs/split.json \
  --ids holiday-flight-change \
  --systems unconstrained xgrammar_any_order ours \
  --template experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json \
  --strict-determinism --seed 0 --repetitions 1 --weight-precision bf16 \
  --schema-context omit --semantic-scoring revised60-facts-v1 \
  --max-hole-tokens 4096 --context-headroom-tokens 8 \
  --generation-seconds 300 \
  --session-deadline "$FLIGHT_SESSION_DEADLINE" \
  --source-revision "$FLIGHT_SOURCE_REVISION"
```

The normal deployment must set SCHEMA_COMPILER and SCHEMA_RUNTIME to the Linux
binaries. The runner supplies the schema to both full-document baselines and uses
the established semantic-question interface for SchemaMason. The new flight ID
has no frozen corpus semantic rubric: expect an unscored semantic field. After
syncing raw results to the Mac, independently validate each output and compare
parsed JSON with task.json's reference. Preserve every output, including all-pass
results; do not claim a failure split before observing one.

## Verified fallback examples from existing GPU runs

These are historical Qwen3-8B greedy outputs from the synced December 8 cohort,
not fresh GPU runs. Schema validity was independently rechecked against the
schema embedded in each saved result. Semantic pass below is the recorded rubric
outcome. Full prompts, schemas, outputs, source paths, and hashes are in
fallback-comparison.json.

| Task | Unconstrained | XGrammar | SchemaMason |
|---|---|---|---|
| M-eval-286: kombucha batch log | Schema + semantic pass | Missing initial_brix_pct for juice sweetening | Schema + semantic pass |
| M-eval-267: vessel inspection log | Schema + semantic pass | Missing plating_micron_measurements for structural inspection | Schema + semantic pass |
| M-eval-290: cheese batch log | Schema + semantic pass | Missing brine_density_sg and salt_concentration_pct for washed fermentation | Schema + semantic pass |

The vessel inspection is the simplest fallback: the model selects a structural
inspection but XGrammar's output omits all five thickness measurements. The
kombucha example also exercises interacting if/then and oneOf constraints.
For a fresh fallback comparison, rerun the same command with a fresh output path
and `--ids M-eval-267 M-eval-286 M-eval-290`. Label these examples as selected after
inspecting corpus failures, not as a representative benchmark sample.
