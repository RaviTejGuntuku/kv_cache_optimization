# Vista container troubleshooting — 2026-11-01

## Findings

Both container families have run on Vista. The later prefetch work used the
SGLang/LMCache image, while the existing automated Headroom 2 extension supervisor
used the older vLLM image. The failed conversions and subsequent experiment
failures had different causes; they were not one general Docker incompatibility.

| Purpose | Image on Vista | Stack |
| --- | --- | --- |
| Headroom 2 extension supervisor | `kv-cache-research_vista-cu128.sif` | Torch 2.9.0+cu128, vLLM 0.11.2, Transformers 4.57.1 |
| Latest recorded Vista prefetch pilot | `kv-cache-asap-prefetch_sglang-454228e-runtime-v2.sif` | Torch 2.9.1+cu129, patched SGLang, LMCache |

The images live under `/scratch/11504/ravitejg/containers/`.

## Evidence checked

- Live SSH access to `ravitejg@vista.tacc.utexas.edu`; host is ARM64 (`aarch64`).
- Registry configuration confirms both published images are `linux/arm64`.
- The NVIDIA `25.06-py3` base publishes an ARM64 variant too.
- Existing image files and checksum sidecars remain on Vista.
- Remote Slurm accounting and original stdout/stderr logs were inspected.
- Original logs were copied to
  `.codex_state/vista_troubleshooting/20261101/remote_logs/`.
- Public registry configuration snapshots and the diagnostic payload are saved
  under `.codex_state/vista_troubleshooting/20261101/`.
- Six runtime-validator tests and ten supervisor tests passed locally. The
  runtime tests reconstruct the patched SGLang sources in an isolated temporary
  checkout and verify the current eight-patch contract.
- Shell syntax checks passed for the prefetch runtime helper, image publication
  job, pilot job, experiment launcher, and diagnostic job.
- The local Docker client exists, but its Colima daemon is stopped. No image
  rebuild was attempted.

## Failure history recovered from Vista

| Job | Result | Diagnosis from logs |
| --- | --- | --- |
| 1025977 | COMPLETED, 2m05s | Original vLLM Headroom 2 extension pilot completed; cached local QUEUED status was stale. |
| 1026841 | TIMEOUT, 45m08s | Apptainer image preparation was still running when the allocation expired. |
| 1027444 | FAILED, 9s | Image publication was launched from a staging directory missing a required repository script. |
| 1027454 | COMPLETED, 65m33s | Old SGLang image conversion/publication succeeded on the CPU `gg` partition. |
| 1027560 | FAILED, 32s | Runtime validator rejected the old image: `kernels version mismatch`. |
| 1027841 | COMPLETED, 67m00s | Corrected SGLang runtime-v2 image conversion/publication succeeded on `gg`. |
| 1028103 | FAILED | Git safety prevented inspection of `/opt/sglang`. |
| 1028123 | FAILED | Instrumentation patch contract mismatch; host compiler leakage was also logged. |
| 1028182 / 1028207 | FAILED | Server processes were killed during startup; later specs identify host-cache memory sizing as a predecessor issue. A killed process alone does not prove OOM. |
| 1028234 / 1028303 | FAILED | Cache-source measurement invariants failed after server execution. |
| 1028332 / 1028373 | FAILED, about 37m | Runtime checks passed and measurements ran, then scientific validation failed. |

The September 27 local pilot validation includes missing `layer_compute` events.
Its `runtime_validation.json` reports `valid: true` on an NVIDIA GH200 with Torch
2.9.1+cu129, but its `pilot_validation.json` reports `passed: false`. Runtime
compatibility and valid measurements are separate gates.

The conversion logs contain xattr/EPERM warnings even for successful jobs. Those
warnings alone are not a reason to rebuild the image. The earlier scratch-cache
fix is present in `scripts/prepare_vista_asap_prefetch_runtime.sh`; shared scratch
free space does not establish an individual user's quota headroom.

## Verified original automated pilot

The complete raw result directory for job 1025977 was retrieved to:

```text
experiments/results/20260926T034337Z__headroom_2_extension_pilot/
```

Local artifact verification passed for all eight inventoried files. All 17
scientific checks in its validation report passed. Remote artifacts were kept.
No new plots or analysis were generated as part of this troubleshooting.

The supervisor's saved state was left intact; its old QUEUED label is not current
scheduler evidence. A later supervisor recovery can reconcile that state.

## Current image/source mismatch

The pinned SGLang OCI manifest is:

```text
docker://ravitejg/kv-cache-asap-prefetch@sha256:bda67b328e34c525a168c6b9f4eb61d767396ac8b0861f5d0b047b329e6813b1
```

Its registry build history applies four SGLang research commits. The latest
Dockerfile adds four more commits, while the current runtime validator requires
eight and imports a later device-demotion API. The old pinned image therefore
does not implement the current source contract. An otherwise working ARM64/CUDA
image must not be presented as ready for today's measurement code.

Historical SIF SHA-256 recorded by the publication job and current sidecar:

```text
612306b28b0c3ed9b3f2fc383c389e7be0158b1634301d1ed2fc37ed2fe42c68
```

The original vLLM registry ARM64 manifest is
`sha256:a5160bc2ceaa36a066cc1e777784cf8d6161efda9953f4d9b9879b96d1ed3066`;
the recorded SIF checksum is
`c923c4d510b04a4426f4f59b39862cbf2e10e9858c135547d3ba653c3d62f444`.
Registry digests and SIF checksums identify different artifacts and must not be
compared to each other.

## Fresh diagnostic session

The user authorized agents to submit Vista allocations/jobs and requested the
corresponding AGENTS.md update. That policy change is committed separately.
Manual container-image building/publication and RunPod safeguards remain intact.

Job **1113406** requests one node on `gh-dev`, with a 15-minute walltime.
TACC's submission accounting hook requires `-A CCR26042`; the lowercase
`ccr26042` returned by Slurm associations was rejected before any job was created.

Diagnostic files on Vista:

```text
/scratch/11504/ravitejg/kv_cache_diagnostics/20261101/
```

The batch payload checks both existing image checksums, inspection, CPU startup,
imports, a tiny GPU matrix multiplication and host/device transfer, then runs
the current SGLang runtime validator against the old image. It records smoke
status separately from the expected contract failure. It does not rebuild or
pull images, download models, or run experiment measurements.

### Fresh results

Job 1113406 **COMPLETED** with Slurm exit `0:0` in **1m26s**, on
`c642-061.vista.tacc.utexas.edu`, NVIDIA GH200 120GB, driver **590.48.01**.
The diagnostic payload ended normally. Slurm accounting records completion;
the queue may retain a COMPLETING entry during node cleanup.

| Check | vLLM image | SGLang runtime-v2 image |
| --- | --- | --- |
| Full SIF checksum | PASS | PASS |
| Apptainer inspection / ARM64 startup | PASS | PASS |
| Torch CUDA initialization | PASS, Torch 2.9.0+cu128 | PASS, Torch 2.9.1+cu129 |
| Tiny GPU matrix multiplication and transfer | PASS | PASS |
| Framework, Transformers, LMCache and native extension imports | PASS | PASS |
| Current SGLang research contract | Not applicable | FAIL: missing `ASAPEvictDeviceCacheReqInput` |

The SGLang image reports `kernels==0.14.1`, Transformers 5.3.0, and four research
commits. The current validator fails at its device-demotion API import before
reaching its eight-patch comparison. The recorded diagnostic status is
`smoke_exit: 0`, `current_contract_exit: 1`: Slurm completion is not a claim that
the current measurement contract passed.

Fresh logs, image inspection reports, payload, Slurm accounting, and a verified
SHA-256 inventory were pulled to
`.codex_state/vista_troubleshooting/20261101/fresh_job/`. The remote diagnostic
directory was retained. This confirms basic runtime compatibility today; a model
measurement pilot remains necessary after the image/source contract is aligned.

## Recovery sequence

1. Completed: fresh diagnostics and local log verification. Both image smoke
   tests pass; the pinned SGLang image fails the current-source contract.
2. For the current prefetch study, rebuild from the current Dockerfile with
   `--platform linux/arm64` on a Docker build host, under a new versioned tag.
   The user still performs builds and image publication. Retain the existing
   virtual-environment, Torch-library, compiler, and scratch-cache fixes.
3. Verify the registry ARM64 manifest and record its digest. Convert the new
   digest to a *new* SIF filename in a separate `gg` publication job; allow at
   least the observed 67-minute conversion time plus margin. Existing two-hour
   publication scripts provide that margin. Checksum and inspect the image on
   the allocated compute node. Preserve prior images.
4. Prepare a reviewed update pairing the new image digest/path with the current
   eight-patch runtime contract. Keep experiment parameters unchanged.
5. Run a short GPU runtime check before a measurement pilot. Require imports,
   GPU execution, and the exact current runtime contract to pass.
6. Run the approved smallest useful measurement pilot with a fresh run ID.
   Retrieve raw data to the Mac, verify inventory/checksums, and enforce every
   scientific invariant before analysis or recommending a full run.

Do not weaken the validator to accept missing research instrumentation. Do not
repeat a full study to troubleshoot image conversion or package imports.

### Prepared manual rebuild command

Run from the Mac repository root with the Docker build host running and registry
credentials configured. The local Colima daemon was stopped during this audit;
start/configure the build host before running this command. The base digest below
is the ARM64 variant observed in the registry during this troubleshooting.

```bash
docker buildx build \
  --platform linux/arm64 \
  --file containers/Dockerfile.asap_prefetch \
  --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch@sha256:6d46ebd64cfbc74c84e11678c0c5ae298ca97c26171c17a23fd04d23fec5123e \
  --tag ravitejg/kv-cache-asap-prefetch:vista-contract8-20261101 \
  --metadata-file .codex_state/vista_troubleshooting/20261101/new-image-metadata.json \
  --progress plain \
  --push .
```

This command was prepared, not executed. It builds the current eight-patch
recipe; package resolution and native compilation still require a real build.
After publication, inspect the new tag to obtain its ARM64 manifest digest and
use that digest for conversion. Do not point the production launcher at the new
image until its exact runtime contract and a fresh measurement pilot pass.

## JSON / CFG follow-up compatibility — 2026-11-03

The user requested continued Vista troubleshooting for the recent experiments.
The target is now the direct Transformers JSON/CFG runtime, including the
November 2 schema follow-up and November 3 full-context runs. The SGLang rebuild
above concerns prefetch studies and is not a prerequisite for these experiments.
Provider API experiments do not require a Vista GPU runtime.

Recent frozen dependencies, confirmed in `.venv-grammar` and the prepared
follow-up records:

| Package | Required version |
| --- | --- |
| Transformers | 4.57.1 |
| XGrammar | 0.2.8 |
| jsonschema | 4.25.1 |
| huggingface-hub | 0.36.2 |

The RunPod pilots recorded Torch `2.8.0.dev20250319+cu128` on H100. The existing
Vista vLLM SIF has Torch `2.9.0+cu128`, Python 3.12, and Transformers 4.57.1.
It is a candidate for compatibility testing, not an identical reproduction of
the RunPod runtime. Cross-platform greedy outputs and timing must be recorded
as a separate platform/runtime condition, with original model revisions,
prompts, weights precision, and cache semantics preserved.

The current engine supports Qwen and Mistral using Transformers SDPA. The
follow-up's Mistral-Small-24B arm is FULL-only. The earlier CFG capture uses
eager attention and XGrammar masking. None requires vLLM or patched SGLang as
the serving engine.

### Completed local checks

All 20 tests in `test_core`, `test_constraints`, and `test_correlation` passed
with `.venv-grammar/bin/python`. `.venv-analysis` lacks Torch; it is not the
appropriate interpreter for these engine tests. No local dependencies changed.

A diagnostic payload and hashes of all 65 current grammar-headroom Python
sources are prepared under:

```text
.codex_state/vista_troubleshooting/20261103T183147Z__json_vista_compatibility/
```

The payload uses the existing vLLM SIF, reports exact dependency versions, runs
the existing tests, and checks BF16 GPU native/custom decoding equivalence,
FIFO/H2O eviction, original token positions, eager attention capture, and CUDA
grammar masking. It uses tiny randomly initialized models, with model downloads
disabled. It neither installs packages nor modifies the image, experiment
runner, frozen conditions, or prior results. No measurement study is launched.

The proposed diagnostic request is one `gh-dev` node, 15 minutes, account
`CCR26042`. It has not been submitted. The next remote step is blocked on a
fresh user MFA login; the old SSH master is unavailable. After authentication,
stage the payload, submit the bounded diagnostic, retrieve and verify its logs,
then decide whether a separate pinned JSON runtime is actually necessary.

Any production runtime change or new Vista measurement pilot must be documented
in the corresponding study design and approved before implementation. Current
authorization covers troubleshooting and diagnostic job submission, not a full
rerun of the 400-task experiment.

### Remote diagnostic results — November 3

After the user refreshed MFA, job **1119332** ran on `c642-031`, GH200,
driver 590.48.01. It completed its diagnostics in 24 seconds and exited 1
because the exact version gate detected XGrammar 0.1.25 and jsonschema 4.24.0.
All other checks passed: the 20 repository tests, BF16 Qwen/Mistral GPU decoding,
native/custom zero-eviction equivalence, FIFO/H2O eviction with original
positions, eager attention capture, and CUDA grammar masking.

Job **1119340** tested a correction on `c642-082`, using the same immutable SIF
and the same captured experiment sources. Two binary wheels were installed into
a separate scratch directory, not into the SIF or a writable image overlay:

```text
xgrammar==0.2.8
jsonschema==4.25.1
```

The isolated invocation prepended that directory and the captured source tree
to `PYTHONPATH`. The job **COMPLETED**, exit `0:0`, in **43 seconds**. All seven
checks passed, including all required package pins and the transitive dependency
requirements of the selected Transformers/XGrammar runtime. This dependency
check does not claim that unrelated vLLM packages support the substituted
XGrammar version. Use this package directory only with the direct JSON/CFG
Transformers runtime.

Both jobs requested one `gh-dev` node and a 15-minute maximum. No production
launchers or experiment logic changed, no container rebuild occurred, and no
pretrained model weights were downloaded. Both diagnostic payloads have ended;
Slurm may retain COMPLETING entries while nodes finish cleanup.

The corrected runtime on Vista is:

```text
SIF: /scratch/11504/ravitejg/containers/kv-cache-research_vista-cu128.sif
Packages: /scratch/11504/ravitejg/kv_cache_diagnostics/20261103T200144Z__json_vista_pinned_compatibility/packages
Torch: 2.9.0+cu128
Transformers: 4.57.1
XGrammar: 0.2.8
jsonschema: 4.25.1
huggingface-hub: 0.36.2
Python: 3.12
```

Archived wheel SHA-256 values:

```text
97732b6e5f11f21fd98a6cd9525241fc5f9d92f415329200a9adf8fc7453d8ec  xgrammar-0.2.8-cp312-cp312-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl
3fba0169e345c7175110351d456342c364814cfcf3b964ba4587f22915230a63  jsonschema-4.25.1-py3-none-any.whl
```

All eight baseline diagnostic artifacts and all twelve corrected artifacts were
pulled to their local run directories under `.codex_state/vista_troubleshooting/`
and independently verified against their remote SHA-256 inventories. The
corrected directory is `20261103T200144Z__json_vista_pinned_compatibility/`;
`remote_artifacts/` includes the report, logs, package freeze, source manifest,
wheel archives, wheel hashes, payload, and Slurm accounting. Remote copies remain.

**Current gate:** package/engine compatibility passed with tiny randomly
initialized models. Full pretrained model loading, original tokenization,
real-task inference, and scientific pilot validation remain untested on Vista.
The only model snapshots found in the existing cache were older Qwen2.5 models.
The proposed first real-model pilot is recorded in the canonical
`experiments/specs/grammar_aware_compaction_headroom/schema-json-followup.md`.
