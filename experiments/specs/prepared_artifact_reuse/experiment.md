# Twelve-task prepared-artifact comparison

Status (2026-11-29): experiment design, not GPU results. PreparedSchema resident
and disk APIs are implemented and CPU-tested. `implementation.resident_experiment`
now provides the separate resident runner; the original experiment1_gpu runner is
unchanged. Resident preflight has passed all 12 tasks. The largest disk round-trip remains
a separate in-progress diagnostic; no disk performance result is claimed. No GPU session is authorized by this document.

## Fixed workload and settings

Use `../sequential_mask_comparison/review_selection.json`, initial selection unchanged:
S06, S07, S11, T01, benchmark-control-04, S10, T06, T12,
benchmark-control-19, B-kb_451_Normalized, benchmark-stress-12,
benchmark-stress-26. Preserve source prompts, schemas, and independent validation.
No new hand-written tasks or exclusion of difficult cases.

Qwen/Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218;
reasoning OFF; seed 0 per evaluation; temperature 0.6, top_p 0.95, top_k 20.
Use one GPU and one resident model for all systems. Pin software revisions and
record hardware. XGrammar compilation uses one thread. Do not compare new timing
directly against historical timing collected under different implementations.

Systems: ours mask 2; XGrammar any_order=False; XGrammar any_order=True;
llguidance; unconstrained reference. Record removed probability mass per token
for each constrained system with identical measurement definitions. Keep mass
instrumentation enabled in every timing condition; report its CPU/GPU overhead
separately if measurable. Mask mass is diagnostic, not proof of semantic quality.

## Primary experiment: preparation followed by resident generation

Prepare all 12 schemas for each constrained configuration, recording preparation
costs and rejections. Then generate once per task/configuration from resident
artifacts: 12 x 5 = 60 scheduled evaluations, including unconstrained. Compiler
rejections remain in the denominator but do not trigger a generation. This replaces
the earlier 120-evaluation cold-plus-warm proposal: no duplicate cold GPU generation
is needed to measure preparation separately. No automatic retries.

Each document uses fresh KV, RNG, counters, exclusions and matcher state. Preserve
within-document conversation KV. No previous answers are supplied to the model.
Rotate system order by task. Record shared model warm-up separately using no study
schema. Do not decode a study schema in advance to populate hidden lazy caches.

| System | Resident reuse mechanism |
|---|---|
| Ours | Retain PreparedSchema, sealed native mask registry and private runtime plan file; fresh document runtime |
| XGrammar, either ordering | Retain CompiledGrammar and compiler cache; fresh GrammarMatcher per document |
| llguidance | Retain pristine initialized matcher; deep-copy for each document; measure clone cost |
| Unconstrained | No schema artifact; fresh conversation |

Do not count schema-to-grammar-string reuse as compiled llguidance reuse. Include
any lazy preprocessing during the first decode in that evaluation's latency.
Verify ours resident execution makes zero compiler/token-table-construction calls.
For baselines, distinguish explicit recompilation from legitimate lazy mask work;
record and charge the latter during generation. Cached
rejections are reported separately from usable artifacts, with no generation time.

## Timer boundaries

The model is already resident for all timed document evaluations. Shared tokenizer
and backend initialization is measured once and reported separately.

| Measurement | Start | Stop |
|---|---|---|
| Schema preparation | Before schema translation/compilation | Reusable artifact/template ready |
| Resident request latency (primary) | Before fresh document runtime/matcher creation | Final generation result or failure |
| Generation latency | Generator initialized, before prompt processing/prefill | Same final result or failure |
| Disk-loaded request latency (secondary) | Before opening/loading the saved artifact | Final generation result or failure |
| Independent validation | After completed output is available | Validation complete |

Resident request latency includes fresh state initialization, prefill, decoding,
and all runtime/mask work. Generation latency includes every hole's prompt prefill;
no prompt processing may happen before its timer. Validation is separate; also
report validated end-to-end latency where available. Timers are nested, not additive.

Preparation means OCaml compilation, certification and tokenizer linking for ours;
CompiledGrammar construction for XGrammar; schema translation and pristine matcher
initialization for llguidance. Capture serialization separately. Any backend work
that is deferred until decoding remains charged to generation, not omitted.

No additional global answer-token cap. Preserve explicit certified hole allowances
and model context limits; publish them. Generation deadline is 300 seconds per
document, setup timed separately. Save partial outputs and progress. Established
repetition/whitespace loops are not retested; a useful-progress deadline may receive
a separately labeled follow-up after review. Failures never become latency wins.

## Disk loading and file consolidation

One public ours bundle per schema/tokenizer/profile. No required companion plan,
manifest or inspection files; they are contained in the bundle. A private plan file
is materialized once per loaded handle because the C++ runtime currently accepts a
path. Per-document C++ process startup and plan parsing still count toward latency.

Measure CPU prepare/save/load/resident initialization on all 12 schemas. Compare
XGrammar serialized CompiledGrammar load as well. llguidance 1.9.1 exposes no matching
public compiled-parser disk serialization API: report that cell unavailable, not
as zero cost. Run fixed-prefix equivalence checks across resident and loaded modes.
Do not add a whole disk-load GPU matrix initially; resident generation plus measured
disk initialization answers the first reuse question. Any projected sum is labeled
an estimate, not a directly measured disk end-to-end result. OS file cache may be warm.

## Measurements and decision rule

- Outcomes: valid document, schema-invalid document, invalid JSON, compiler rejection,
  preparation error, runtime failure, context exhaustion, generation deadline.
- Semantic correctness separately where existing task-specific ground truth permits;
  do not silently turn schema conformance into a semantic score.
- Times: schema compilation, tokenizer linking/mask preparation, artifact load or
  cache lookup, fresh runtime/matcher initialization, model prefill and decoding,
  runtime/mask work, independent validation, end-to-end elapsed wall time.
  Nested timers are explicitly labeled and never double-counted in totals.
- Output tokens, holes/model calls, removed mass sum and mean, EOS availability,
  partial output and repetition diagnostics. Keep all raw outputs.
- Artifact disk bytes, retained schema-specific CPU memory (including native child
  processes), shared tokenizer overhead, preparation/load peak memory, and GPU
  request peak above the model baseline. Label native counters versus RSS/PSS
  estimates, sampling intervals and possible shared-page double counting.
- Artifact save/load time; preparation and resident latency per task and aggregate.
  Compare latency on paired valid completions as well as all scheduled outcomes.

Show both XGrammar order variants initially. A candidate dominates on this workload
only if it loses no valid completion, adds no failure, and improves paired-valid
latency beyond timing noise. If neither dominates, keep both. One seed/12 tasks
does not establish universal superiority. Never select a variant separately for
each task after observing results and present that oracle as a single baseline.

Report preparation amortization at N=1,5,10,100 as explicitly labeled projections.
Repeated identical prompts isolate artifact effects; they do not establish a
multi-document semantic generalization claim. That needs distinct source documents
sharing schemas in the later paper experiment.

## Launch gate and duration

Before provisioning: finish runner adapters; CPU-test cold/resident/loaded masks
and isolated document state; verify timers and raw-output checkpoints. Start the
GPU run with two real workload tasks across all five configurations, then
estimate remaining time from measured setup/decode and known deadline cases.
Pilot evaluations remain part of this cohort.

Budget roughly 1–2 hours initially, not a guaranteed completion estimate. The
generation-only ceiling for all 60 evaluations at five minutes is five hours;
most observed tasks finish much sooner. Stop and report the pilot estimate before
expanding GPU resources. Do not provision a GPU until the user approves its session.

## Current readiness and deliverables

- Implemented: resident PreparedSchema handle; versioned disk bundle containing
  prepared tables; load compatibility checks; fresh document state; one private
  runtime plan materialization per handle, cleaned on close.
- Verified: 70 CPU tests passed, including real Qwen-tokenizer masks and scripted
  CPU document generation through all five configurations on S11, timing boundaries,
  per-token mass, partial failures, disk persistence and request isolation. These
  are functional checks, not GPU performance evidence.
- Implemented: resident backend adapters, separate XGrammar caches per ordering
  variant, fresh llguidance matcher clones, timing hooks, per-token baseline mass,
  raw outcomes and partial outputs. Resident preflight completed: ours12/12, XGrammar12/12 in each ordering mode,
  llguidance5/12 with7 compiler rejections. Accepted baselines passed prefix/reset
  checks. Large-workload disk diagnostics remain separate from the ready resident pilot.
- No GPU run for this protocol has started. Existing 72-evaluation results used
  cold preparation and must not be relabeled as resident-artifact results.
- Deliverables: per-task outcome/timing table; validity counts with distinct failure
  categories; preparation/init/generation breakdown; paired-valid latency plot;
  token-work and mask-mass diagnostics; separately labeled amortization projections.

Primary hypothesis: after reusable preparation, deterministic structural generation
can reduce learned generation work while preserving schema conformance. Cached
compilation alone is not unique to ours and does not guarantee a performance win.

## Runner commands

CPU preparation, disk round-trips and baseline fixed-prefix checks (no GPU/model):

```sh
.venv-structured-gen/bin/python -m implementation.resident_experiment \
  --cpu-only --output experiments/results/UNIQUE_CPU_DIRECTORY
```

On an already-authorized single GPU, after freezing/building the same source:

```sh
python -m implementation.resident_experiment \
  --output experiments/results/UNIQUE_GPU_DIRECTORY --generation-seconds 300
```

The first two tasks are S06 and S11; S11 exercises llguidance generation rather
than having the pilot contain only llguidance compiler rejections. Preparation
and result files are immutable. An existing output directory is not silently
rerun; interrupted evaluations require explicit accounting. CPU disk diagnostics
run in a separate process from GPU timing and do not prewarm study matchers.

The native runtime uses an explicit ready/start handshake for measurement: loading,
artifact validation and document state initialization finish before the generation
timer starts; deterministic plan execution begins only after that timer starts.
Build native executables with CMAKE_BUILD_TYPE=Release for measurements and retain
binary/source hashes. Debug CPU smoke timings are not performance comparisons.
The pilot records process-tree memory snapshots and sampled RSS peaks; its retained
deltas are estimates with previously retained artifacts, not isolated exact sizes.
The paper memory attribution uses the isolated-worker protocol in experiment_2.md.

Local preflight artifacts: experiments/results/20261129_resident_artifact_cpu_resident_final.
Earlier CPU export diagnostics were interrupted deliberately after profiling excess
JSON copies; preserve them as partial diagnostics, not compiler failures. The current
large-bundle diagnostic is experiments/results/20261129_resident_artifact_cpu_bulk_io;
its disk round-trip is still in progress. The stress-12 bundle alone is approximately
849 MiB in JSON form. Do not infer small disk or peak-load memory costs from the
resident-generation API. This secondary cost remains an explicit measurement.

## Approved paired GPU protocol (2026-11-29)

Supersedes the resident-only 60-evaluation matrix above: the user approved actual
cold and resident generations, 12 x5 x2 =120 scheduled cells. Same seed/input, fresh
KV per document, no retries. Preparation occurs immediately before the cold
generation; resident reuses that exact artifact with fresh document state.
Per-phase timers are measured directly; total cold time is the explicitly labeled
sum of preparation and validated request time (sampling/setup diagnostics excluded).
Confirmed outside-string trailing-whitespace loops at the deadline skip the paired
resident generation, recorded as not_run_known_loop, never as a measured latency.
Pilot S06/S11 (20 cells), then the remaining ten tasks (100 cells). If fixes are
needed, preserve the failed pilot as a separate diagnostic cohort.
One L40S, $1.09/hour, four-hour lifecycle guard; sync raw results during execution.

Optional timing-repeat subset, frozen before GPU outputs: S06, S11, T06,
benchmark-stress-26. If primary timing differences are comparable to observed
noise, run two additional same-seed cold/resident pairs on this subset (up to
80 additional cells across five systems). They are timing repeats, not independent
correctness trials or recovery retries. Preserve loop-skip policy and guard limit.
