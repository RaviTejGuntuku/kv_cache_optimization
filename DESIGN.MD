# KV Workload Lab Design

## Purpose

KV Workload Lab is a local, GPU-free research artifact for fabricating, importing, simulating, and visualizing LLM prompt workloads where KV pages are first-class reusable objects.

It supports two input modes:

- Synthetic generation: create runnable prompt streams whose reusable spans satisfy user-specified memory-access constraints as closely as possible.
- Trace/bundle ingestion: sample raw traces or import existing annotated workload bundles, preserving only reuse metadata that is actually present.

The output is one normalized workload product. The command-line tools, programmatic API, cache-policy simulator, and dashboard all consume the same artifact schema.

## Non-Negotiable Page Unit

The canonical storage/access unit is one KV page.

For this tool:

- `1 KV page == 1 vLLM block == 1 LMCache chunk`
- `page_tokens` is the vLLM block size and the LMCache chunk size.
- There is no user knob for LMCache/vLLM divergence.

This is intentional: the artifact is for apples-to-apples cache-policy and tiering studies. If a serving backend cannot run with this equality, the exporter or downstream runner should fail validation instead of silently changing the workload semantics.

## Core Files

The implementation lives in `benchmarking/workload_lab/`.

- `schema.py`: dataclasses for model profiles, memory tiers, workload specs, requests, reusable objects, logical segments, and page accesses.
- `generator.py`: deterministic synthetic workload generator.
- `sampler.py`: raw trace sampler for JSON/JSONL prompt or conversation data.
- `empirical.py`: importer for the repo's existing empirical headroom bundles.
- `policies.py`: local cache simulator for `OPT`, `LRU`, `FIFO`, and `RRIP`.
- `exporters.py`: artifact writer for the normalized workload bundle.
- `run_db.py`: SQLite run registry for remembering generated/imported/sampled workloads.
- `server.py`: local HTTP server that lets the dashboard load registered runs.
- `cli.py`: command-line interface.

The local dashboard is `tools/workload_lab_dashboard/index.html`.

## Artifact Contract

Every exported workload directory contains:

- `manifest.json`: high-level workload configuration, model KV sizing, tier capacities, arrival rate, concurrency, and the page/chunk invariant.
- `objects.jsonl`: reusable logical objects. Each object maps to a contiguous logical sequence of KV pages.
- `requests.jsonl`: runnable LLM prompt requests with tenant/session IDs, prompt text, segment annotations, and reusable object references.
- `page_trace.jsonl`: normalized page-access stream used by simulators and the dashboard.
- `audit_report.json`: target constraints, achieved metrics, policy simulation results, and deviations.

Production serving systems naturally have requests and prompt text. They may also have reusable object metadata for structured RAG, prompt templates, tools, or conversation-memory systems. They generally do not emit `page_trace.jsonl` or `audit_report.json`; those are research artifacts derived from request annotations and model/page sizing.

## Persistent Run Database

CLI commands that create workload artifacts register each run in a local SQLite database by default:

```text
generated/workload_lab/runs.sqlite
```

The run registry stores:

- run ID
- workload ID
- source mode
- artifact directory
- creation time
- request/object/page-access counts
- model ID and page size
- command/source metadata

The database is intentionally an index over artifact directories, not a replacement for the exported JSON/JSONL files. This keeps the artifacts easy to inspect, diff, copy, and archive while letting the dashboard remember previously-created workloads.

Use `--db` to choose another registry path and `--no-register` to create artifacts without inserting a run record.

## Criteria-Driven Creation

Workloads can be created from criteria in three equivalent ways:

- Python API
- CLI flags
- dashboard form backed by `POST /api/workloads`

The dashboard form writes artifacts, registers the run, refreshes the run list, and immediately loads the new run into the visual inspector. The shell wrapper `scripts/workload_lab_generate.sh` exposes the same major criteria as environment variables for reproducible experiment scripts.

The normal dashboard workflow is:

- upload one raw trace file and sample it into a workload, or
- choose synthetic mode and generate from seed/criteria, or
- point at a local empirical bundle path.

The browser does not ask for `manifest.json`, `requests.jsonl`, `objects.jsonl`, and `page_trace.jsonl` as separate inputs. Those files are generated artifacts on disk, not the primary UI input.

Important criteria include:

- source mode: synthetic, raw trace sample, empirical bundle
- raw trace path or empirical bundle root
- request count
- tenant count
- arrival rate
- concurrency
- page tokens
- HBM/DRAM/SSD capacity
- HBM/DRAM/SSD KV fraction
- target and maximum reuse distance in pages
- reusable object pages
- objects per request
- unique pages per request
- seed

## Model-Aware KV Sizing

The model profile defines:

- number of transformer layers
- number of KV heads
- head dimension
- dtype bytes

The tool computes:

```text
KV bytes per token = 2 * layers * kv_heads * head_dim * dtype_bytes
KV bytes per page  = KV bytes per token * page_tokens
```

Each memory tier has:

- total bytes
- KV fraction
- derived KV bytes
- derived KV page capacity

The tier page capacity is what the policy simulator uses.

## Reusable Objects and Segments

A reusable object is a logically contiguous span of text content. Its pages are contiguous in the prompt's logical text order, not necessarily contiguous in physical memory.

Each request is split into segments:

- cache-candidate reusable-object spans
- unique gaps or tails that should not be treated as reusable

Synthetic workloads create both the reusable object catalog and the prompt stream. Imported empirical bundles use existing `object_occurrences` metadata to recover reusable spans. Raw traces without metadata are treated as runnable prompt samples with no reusable objects; the tool does not infer reuse from text similarity.

## Synthetic Workload Generation

Synthetic generation is deterministic under a seed. It creates:

- reusable object texts with stable page IDs
- tenant/session assignment
- request order
- arrival times derived from arrival rate
- unique per-request tail pages
- page traces and reuse distances

The current generator targets reuse distance by controlling the object stride and working set. If exact constraints cannot be met, the audit report records achieved values and deviations.

This design favors explicit, inspectable access patterns over LLM-generated realism. Prompt text is runnable, but the generator is not intended to produce natural language quality as its primary objective.

## Raw Trace Sampling

The raw sampler accepts JSON or JSONL and extracts prompt-like fields:

- `prompt`
- first conversation message from `conversations` or `conversation`

Sampling can reorder requests to create a more useful workload order, but it does not fabricate reusable object annotations. This keeps the distinction clear between real trace content and research-imposed cache structure.

## Empirical Bundle Import

The empirical importer reads the repo's existing workload bundle format:

- `manifest.json`
- `objects.jsonl`
- `requests.jsonl`

When `requests.jsonl` contains `metadata.object_occurrences`, each occurrence becomes a cache-candidate segment. Token gaps around annotated occurrences become unique non-cache segments. This aligns the normalized page trace with manual validation: reusable accesses come only from explicit annotations.

## Cache-Policy Simulator

The simulator runs locally and requires no GPU. It replays `page_trace.jsonl` through tier capacities derived from the workload manifest.

Supported policies:

- `OPT`: evict page whose next use is farthest in the future
- `LRU`: evict least recently used page
- `FIFO`: evict oldest inserted page
- `RRIP`: approximate re-reference interval prediction

All policies share the same normalized page accesses, making results comparable across HBM, DRAM, and SSD capacity settings.

## Dashboard

The dashboard is a static local HTML file that can run in two modes.

When launched through the local server:

```bash
python3 -m benchmarking.workload_lab.cli serve-dashboard
```

it reads the persistent run database via local API endpoints and lets the user select previously-created workloads. The selected registered run provides the data for the heatmap, policy results, and request inspector.

The dashboard renders:

- workload summary
- tier KV capacity table
- reuse-distance histogram
- clickable block-frequency heatmap
- cache-policy results
- hot pages and object mapping
- request and segment inspector
- selected block inspector
- selected page history

The dashboard does not own generation logic. It is a viewer over the persistent run database and the artifacts produced by the Python library and CLI.

The heatmap is intended as a debugging surface, not just a graphic. It is a square tile grid where each tile corresponds to one logical KV page/block. Tiles are sorted by touch count, and color encodes frequency: cold blocks are pale, while the most frequently touched blocks are darker red.

A clicked block reports:

- page ID
- total touches
- reuse-event count
- object ID or unique-span status
- request ID
- segment ID and segment kind
- token range
- block text excerpt
- previous request/access if any
- reuse distance in distinct pages
- reuse distance in requests
- reuse distance in intervening accesses

Trace rows store this metadata under `PageAccess.metadata` when generated by workload-lab. Older artifacts can still load, but they will have less detailed click-through information.

## Programmatic Interface

The Python modules are importable directly:

```python
from pathlib import Path
from benchmarking.workload_lab.schema import WorkloadSpec, MemoryTierSpec, model_profile, gib
from benchmarking.workload_lab.generator import generate_synthetic
from benchmarking.workload_lab.exporters import export_workload

spec = WorkloadSpec(
    workload_id="example",
    source_mode="synthetic",
    model=model_profile("Qwen/Qwen2.5-7B-Instruct"),
    page_tokens=256,
    tiers=[
        MemoryTierSpec("HBM", gib(24), 0.70),
        MemoryTierSpec("DRAM", gib(128), 0.60),
        MemoryTierSpec("SSD", gib(512), 0.50),
    ],
    request_count=64,
    tenant_count=4,
    arrival_rate_rps=8.0,
    concurrency=8,
)
workload = generate_synthetic(spec)
export_workload(workload, Path("generated/workload_lab/example"))
```

The CLI wraps the same API and is the recommended reproducible interface for experiments.

## CLI Examples

Generate a synthetic workload:

```bash
python3 -m benchmarking.workload_lab.cli generate-synthetic \
  --output-root generated/workload_lab/synthetic_example \
  --workload-id synthetic_example \
  --request-count 64 \
  --tenants 4 \
  --arrival-rate 8 \
  --concurrency 8 \
  --target-reuse-distance-pages 256 \
  --hbm-gib 24 \
  --dram-gib 128 \
  --ssd-gib 512
```

Import an existing empirical bundle:

```bash
python3 -m benchmarking.workload_lab.cli import-empirical \
  --bundle-root datasets/processed/empirical_headroom/mixed_reuse_1024req \
  --output-root generated/workload_lab/mixed_reuse_1024req \
  --workload-id mixed_reuse_1024req \
  --request-count 1024 \
  --page-tokens 256
```

Sample a raw trace:

```bash
python3 -m benchmarking.workload_lab.cli sample-trace \
  --source datasets/raw/sharegpt_raw.json \
  --output-root generated/workload_lab/sharegpt_sample \
  --workload-id sharegpt_sample \
  --request-count 128
```

This command goes from raw LLM trace to sampled workload artifacts and registers the resulting run in the persistent run database unless `--no-register` is supplied.

Use the shell wrapper with criteria as environment variables:

```bash
MODE=trace \
SOURCE_TRACE=datasets/raw/sharegpt_raw.json \
WORKLOAD_ID=sharegpt_shell_sample \
REQUEST_COUNT=128 \
TENANTS=8 \
ARRIVAL_RATE=12 \
CONCURRENCY=16 \
HBM_GIB=24 \
HBM_KV_FRACTION=0.70 \
scripts/workload_lab_generate.sh
```

Re-run policy simulation:

```bash
python3 -m benchmarking.workload_lab.cli simulate \
  --workload-root generated/workload_lab/synthetic_example \
  --policies OPT,LRU,FIFO,RRIP
```

Inspect a workload:

```bash
python3 -m benchmarking.workload_lab.cli inspect \
  --workload-root generated/workload_lab/synthetic_example \
  --request-index 0
```

List registered runs:

```bash
python3 -m benchmarking.workload_lab.cli list-runs
```

Serve the dashboard backed by the persistent run database:

```bash
python3 -m benchmarking.workload_lab.cli serve-dashboard
```

## Validation Expectations

Manual validation should check:

- `manifest.json` page size equals both vLLM block size and LMCache chunk size.
- tier `kv_pages` equals `floor(total_bytes * kv_fraction / page_bytes)`.
- every cache-candidate segment has an `object_id`.
- every reusable object maps to page IDs.
- `page_trace.jsonl` accesses follow request order and segment order.
- reuse distances agree with distinct page touches since previous use.
- policy simulator outputs are deterministic for a fixed artifact.

## Known Limits

- The synthetic generator currently targets reuse distance by object stride and working-set construction. More exact constraint solving can be added without changing the artifact schema.
- The raw sampler intentionally does not derive reusable objects from unstructured text similarity.
- The local simulator models page residency and promotion/demotion behavior, not full vLLM/LMCache runtime latency.
