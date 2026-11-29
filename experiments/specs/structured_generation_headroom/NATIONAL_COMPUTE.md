# National Compute Public Research: provisioning and execution runbook

Status: **separate ROCm runner prepared and locally tested; container build and MI355X hardware validation pending. No node requested or contacted**. The user will request the machine and supply its **PUBLIC_IP and assigned GPU model**. Do not request paid capacity, spend the credits, or initiate provisioning on the user's behalf.

This runbook applies to [the structured-generation headroom experiment](EXPERIMENT.md). The copied ROCm implementation is listed below. The existing Vista/RunPod implementations remain unchanged. Hardware compatibility and completion time must still be established on the assigned node.


## Prepared ROCm copy (2026-11-12)

The user authorized preparing this copy locally, before requesting the lease. No paid request, SSH connection, GPU allocation, image build/publication, or GPU execution was performed during preparation.

| New file | Purpose |
| --- | --- |
| `benchmarking/grammar_headroom/national_compute/run.py` | Copied 44-schema runner; explicit MI355X/HIP and lease checks; immutable manifests |
| `benchmarking/grammar_headroom/national_compute/session.py` | Copied inference session; upstream XGrammar `torch_compile` mask backend |
| `benchmarking/grammar_headroom/national_compute/request.py` | Copied timed request/scoring path; only three allowed modes; atomic no-replace publication |
| `benchmarking/grammar_headroom/national_compute/smoke.py` | All-eight-GPU BF16 matmul/SDPA, XGrammar bitmask oracle, llguidance bias transfer, dependency checks |
| `benchmarking/grammar_headroom/national_compute/download.py` | Exact indexed checkpoint downloads; disk preflight; no cache pruning |
| `containers/Dockerfile.headroom44_rocm` | Separate ROCm 7.0.2/PyTorch 2.8 image recipe |
| `scripts/execute_headroom44_nationalcompute.sh` | Host/container launcher, permission checks, audit, phase gates and deadlines |
| `scripts/headroom44_nationalcompute_workers.sh` | Eight independent CPU-pinned/GPU-isolated workers and raw artifact sealing |

This is a platform port, not a new decoder. XGrammar 0.2.8 already supplies a `torch_compile` mask implementation documented to support ROCm ([upstream source](https://github.com/mlc-ai/xgrammar/blob/v0.2.8/python/xgrammar/matcher.py)). Its parser/compiler and schema options are unchanged. This copy explicitly selects that mask backend rather than assuming the original CUDA-oriented automatic dispatch works. Mask compilation is warmed outside measured requests at each loaded model's vocabulary size. Report the backend in all performance comparisons; do not pool AMD timings with previous CUDA measurements.

The base image is AMD's documented `rocm/pytorch:rocm7.0.2_ubuntu24.04_py3.12_pytorch_release_2.8.0` ([AMD installation guide](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.0.2/install/3rd-party/pytorch-install.html)). The recipe constrains pip to retain that image's PyTorch build. The **user builds/publishes** the image under the project GPU policy. No base-image pull, container build, Linux dependency installation or HIP execution has been verified locally on the Mac. Resolve the chosen base digest when building; the launcher records the final local image ID and image inventory. Do not use `latest`.

Build command for the user, from the repository root on an appropriate Docker build machine:

```bash
docker build --platform linux/amd64 -f containers/Dockerfile.headroom44_rocm -t headroom44-rocm:prepared .
```

Do not include the whole repository as an image layer: this recipe copies only the requirements file; runtime source is mounted read-only. Transfer the repository source to `~/experiment/src` without credentials, local environments, `.git`, caches or historical results. Have the built image available on the node before invoking the launcher (load or pull the user's published image). The launcher never builds or publishes images and never implicitly pulls them.

Run phases separately, in this order:

1. `smoke`: audit host and image; validate all eight MI355X devices, native tensor operations and mask paths. Success writes a no-overwrite image-specific smoke approval. This does not prove model integration or schema correctness.
2. `setup`: download four exact model revisions, approximately 107.56 GB of indexed weights plus metadata and 20 GiB disk reserve. No existing cache pruning. Outbound host networking is used only for this download phase.
3. `pilot`: run the existing 42-cell real-model pilot, no network, preserving the reasoning/final split and timing instrumentation. Each worker warms both actual decoder integrations on its loaded tokenizer/model. Copy sealed workers to the Mac, merge, seal, independently validate/analyze, and estimate remaining wall time before starting full.
4. `full`: run 528 primary cells once, no network. Requires `~/experiment/data/pilot-approved.json`, written on the Mac after verified retrieval, then copied to the node. It must contain `mac_verified: true`, the exact `image_id`, `pilot_run_id` and a 64-character `inventory_sha256` for the verified merged pilot. This is an operational gate; the launcher checks those fields, not an attestation service. Recheck pilot/source/image hashes before writing approval.

The copied assignment uses `(task_index * 4 + model_index) % 8`: **66 primary cells per GPU**, all three modes for a model/schema together. Each worker loads one model; each of the four models has two dedicated GPUs. Settings, frozen inputs, revisions, case identities and scoring match the original study; only assignment and platform/mask metadata differ. Each worker gets eight distinct CPU affinity threads (64 total minimum). `ROCR_VISIBLE_DEVICES` selects one physical GPU and inherited HIP/CUDA visibility masks are removed to avoid double filtering. Each worker sees logical device zero through PyTorch's `torch.cuda` namespace, which is also used by HIP.

The launcher requires `sudo -n true`, uses the caller's UID, numeric GPU device groups, no additional capabilities, no published ports, and no network in smoke/pilot/full. It stops starting requests before `WORKLOAD_STOP_AT` with a 605-second margin and has an outer process timeout. Set that deadline **at least 30 minutes before actual lease expiry**. Expiry times must come from the lease, not an assumed four hours after starting a command. The script preserves partial results and never releases/reboots/shuts down the machine. GPU work stopping does not end billing.

The quoted offer is **$24 per whole node-hour; four hours cost $96**, within the reported $100 credit balance. Local preparation removes code-writing time from the lease, but four hours is still an estimate, not a guarantee: image transfer, approximately 108 GB downloads, HIP compatibility and observed pilot lengths determine feasibility. Proceed to full only if the pilot-derived estimate fits the remaining compute window plus backup reserve.

Local checks completed: Python compilation, Bash syntax, three unit tests verifying exact input/grid parity, paired 66-cell sharding, immutable writes and upstream mask selection. Command:

```bash
.venv-structured-gen/bin/python -m unittest benchmarking.grammar_headroom.national_compute.test_local
bash -n scripts/execute_headroom44_nationalcompute.sh scripts/headroom44_nationalcompute_workers.sh
```

**Pending on the assigned machine:** image build/package resolution, host driver compatibility, actual HIP mask compilation, all-device smoke, real-model pilot, GPU timing validation, Mac retrieval and analysis. If a check fails, retain logs and stop before full. The NVIDIA B300 path remains an outline only; this prepared launcher deliberately rejects non-MI355X hardware.

## 1. Resource contract and limits

- One whole **eight-GPU machine**, either **NVIDIA B300** or **AMD MI355X**.
- Access only through `ssh ubuntu@<PUBLIC_IP>` on port **22**. No extra inbound ports, notebooks, web servers, Docker port publishing, or public results dashboard. View results on the Mac after retrieval.
- No multi-node networking, RDMA, NCCL collectives, tensor parallelism, or distributed process group is needed. Each GPU runs independent requests.
- Host layout is `~/experiment/{src,data,outputs,logs}`.
- Local storage is **ephemeral**. Lease release or preemption destroys it. Back up completed records throughout execution, not just at the end.
- Prefer GPU containers; do not install/upgrade host drivers, Docker, CUDA, ROCm, or other host packages without further instruction. If a required host component is absent, report it.
- **Never release, reboot, reimage, power off, or shut down the node.** Stopping this experiment's processes or containers does not mean stopping the machine or its billing.
- Do not change SSH settings, firewall rules, server host keys, or `authorized_keys`. Do not disable host-key verification, delete known-host entries, or forward the SSH agent. Resolve a host-key mismatch with the user/provider.
- Do not put credentials in source, scripts, Dockerfiles, command history, logs, Git, or container image layers. The four model repositories used here are public; no Hugging Face token is needed for their downloads. Keep the Mac's private SSH key on the Mac.
- Never delete or overwrite existing results without asking. Use unique run directories, fail on collisions, and preserve failed/partial runs.

## 2. Required handoff before connection

The user supplies:

1. `PUBLIC_IP` and assigned model: **B300** or **MI355X**.
2. Lease expiration/preemption information and any expected preemption notice.
3. The **whole-machine hourly rate**, remaining credits (currently reported as $100), and the user's allowed compute duration.
4. Any provider-supplied host fingerprint, existing container/runtime instructions, or outbound-download restrictions.

Do not infer the hourly rate from RunPod or assume $100 buys a particular number of hours. All eight GPUs may be billed even if some are idle. Budget capacity is `remaining_credits / whole_machine_hourly_rate`, less a reserve. A workload timeout **cannot enforce a billing cap** when agents are forbidden to release the lease: the user/provider controls lease termination. Notify the user before the credit/lease deadline; do not promise that stopping Docker stops charges.

The previous 5 p.m. Central target is not a guaranteed completion time. Give a new estimate after access, compatibility checks, and the on-node pilot. No RunPod session is authorized by this runbook. Coordinate any existing TACC controller before starting a duplicate full study; do not silently combine cohorts.

## 3. Connect and establish permission

Run on the Mac, replacing the placeholder only after the user provides it:

```bash
PUBLIC_IP='<PUBLIC_IP>'
ssh -o ForwardAgent=no ubuntu@"$PUBLIC_IP"
```

On the node, **before system-level changes**:

```bash
if ! sudo -n true; then
  echo 'Root access is unavailable. Stop and report this to the user.' >&2
  exit 1
fi
mkdir -p ~/experiment/{src,data,outputs,logs}
```

If this check fails, stop. Do not work around it by changing sudoers, SSH, groups, or permissions. `sudo -i` is permitted if an interactive root shell is actually needed; normally use scoped `sudo -n docker ...` commands instead. Do not turn the user's whole home directory into a container mount.

Create a fresh audit directory; `mkdir` must fail if it already exists:

```bash
AUDIT="$HOME/experiment/logs/provision-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$AUDIT"
set -o noclobber
{
  hostname
  uname -a
  df -h
  free -h
} > "$AUDIT/system.txt" 2>&1
if ! docker version > "$AUDIT/docker-version.txt" 2>&1; then
  sudo -n docker version >> "$AUDIT/docker-version.txt" 2>&1
fi
if command -v nvidia-smi >/dev/null; then
  nvidia-smi > "$AUDIT/nvidia-smi.txt" 2>&1
  nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv > "$AUDIT/nvidia-devices.csv"
fi
if command -v rocm-smi >/dev/null; then
  rocm-smi > "$AUDIT/rocm-smi.txt" 2>&1
fi
if command -v rocminfo >/dev/null; then
  rocminfo > "$AUDIT/rocminfo.txt" 2>&1
fi
if command -v amd-smi >/dev/null; then
  amd-smi version > "$AUDIT/amd-smi-version.txt" 2>&1
fi
lscpu > "$AUDIT/lscpu.txt"
```

Confirm the assigned family, eight visible GPUs, CPU/RAM capacity, and free space. A CUDA version displayed by `nvidia-smi` is driver capability, not proof of the Python container's CUDA runtime version. A listing alone is not a tensor-compute test. Do not initialize disks, mount new filesystems, or alter the host GPU runtime to make a failed check pass.

## 4. Transfer the project, preserving credentials and results

On the Mac, use a fresh `~/experiment/src` destination, or inspect an existing destination before syncing. For an existing checkout, ask before replacing its source files. Never sync over its outputs.

```bash
PUBLIC_IP='<PUBLIC_IP>'
cd /Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research
rsync -avR --ignore-existing \
  --exclude='.git/' --exclude='.venv*/' --exclude='__pycache__/' \
  --exclude='*.pyc' --exclude='.DS_Store' --exclude='.env' --exclude='.env.*' \
  --exclude='experiments/results/' --exclude='experiments/data/' \
  --exclude='studies/results/' --exclude='archive/' --exclude='sglang/' \
  --exclude='external/' --exclude='.codex/' --exclude='.claude/' \
  -e 'ssh -p 22 -o ForwardAgent=no' \
  ./AGENTS.md ./benchmarking ./scripts ./containers ./experiments/specs \
  "ubuntu@${PUBLIC_IP}:experiment/src/"
```

The command excludes historical datasets, results and local environments. Inspect the selected source paths for credentials before transfer. Do not copy the RunPod guard `.env`, API keys, cloud credentials, private keys, or the whole Mac home directory. Record a source inventory and SHA-256 hashes; for files that already exist remotely, compare hashes rather than assuming `--ignore-existing` updated them. Create a new source snapshot if versions differ and replacement has not been approved.

## 5. Current project compatibility and required adapter

| Component | B300 / CUDA | MI355X / ROCm |
|---|---|---|
| Transformers model inference | Same approach; requires a container/PyTorch build with actual B300 kernel support | Requires a compatible ROCm PyTorch build and working BF16/SDPA model execution |
| llguidance | Existing CPU parser and GPU-tensor mask application need a smoke test | CPU parser is portable; verify its GPU-tensor application under ROCm |
| XGrammar | Verify compilation and its actual GPU mask kernel on B300 | Verify/build the actual ROCm-compatible mask path; generic portability claims are not validation of our pinned build |
| GPU timing | CUDA events and synchronization, checked against wall time | Validate HIP-backed event timing and counters; no CPU fallback presented as GPU time |
| Existing provider checks | Reject this node as neither Vista nor RunPod | Also contain CUDA-version/GPU-name assumptions that need changing |

Relevant code: `benchmarking/grammar_headroom/run_headroom44.py`, `structured_generation_session.py`, `headroom44_model_files.py`, and `analyze_headroom44.py`.

**Do not run the existing RunPod/Vista launchers unchanged.** They assume provider identities, paths, GPU counts and CUDA pins. Do not fake `SLURM_JOB_ID` or `RUNPOD_POD_ID`. Add an explicit `nationalcompute` platform contract and truthful provider/GPU/lease metadata. The original CLI does not accept that platform; the separate `benchmarking.grammar_headroom.national_compute.run` CLI does. Preserve source hashes and audit any code/version changes before the new pilot.

ROCm PyTorch intentionally exposes many APIs through `torch.cuda` and device `cuda`; those names alone are not a CUDA-only dependency. Custom CUDA kernels and CUDA-specific runtime assertions still require inspection. See [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html).

B300 is the lower-porting-risk option for this code. An MI355X assignment is not permission to omit XGrammar, silently change precision, or substitute a custom decoder. If a required mode cannot run faithfully, stop before the full comparison and report the exact blocker while preserving the lease and data.

### Container selection

After inspecting the host, select a vendor-supported PyTorch image for the **assigned GPU architecture and host driver**, and record its immutable digest. For B300 use CUDA; for MI355X use ROCm. Do not reuse the old CUDA 12.8 RunPod image merely because it worked on A100/H100. Do not install a CUDA PyTorch wheel into the ROCm image.

Preserve Transformers 4.57.1, XGrammar 0.2.8, llguidance 1.9.1 and jsonschema 4.25.1 where compatible. Pin the platform-specific PyTorch/Triton/runtime stack separately; disclose necessary version changes as a new hardware/software cohort. Do not install the RunPod requirements blindly if they pull the wrong accelerator stack. Save the image digest, dependency lock, build recipe and runtime-test output.

If building an image, use a small reviewed build context, with no credentials or unrelated data. Install dependencies **inside the container image**, not on the host. Avoid `--privileged`, Docker socket mounts and unnecessary capabilities. Containers must use a suitable non-root user/UID for the bind-mounted workspace; solve container-user issues in the image, not by changing existing result ownership on the host.

Do not publish ports (`-p`/`-P`) or inherit an image's notebook/server startup entrypoint. Override the entrypoint explicitly. Use `--network none` for smoke tests and measured offline runs. A dedicated image/model-download container may use host networking solely for outbound downloads, with its entrypoint overridden to the downloader and no listening services; do not change firewall rules. Finish all dependency/model downloads before timing.

## 6. Minimal GPU smoke test, before model downloads or benchmark runs

After choosing the actual image digest, run on the node. These are templates: substitute `IMAGE` and `EXPECTED_GPU_MODEL`; do not execute literal placeholder images.

```bash
IMAGE='<VERIFIED_PYTORCH_IMAGE>@sha256:<VERIFIED_DIGEST>'
EXPECTED_GPU_MODEL='B300'  # Or MI355X, matching the user-provided assignment.
GPU_ARGS=(--gpus all)     # NVIDIA only.
```

For AMD, use these device/group arguments instead of `--gpus all`, after confirming the device paths exist:

```bash
GPU_ARGS=(--device=/dev/kfd --device=/dev/dri)
for gid in $(stat -c '%g' /dev/kfd /dev/dri/render* | sort -u); do
  GPU_ARGS+=(--group-add "$gid")
done
```

With the fresh `AUDIT` directory from section 3:

```bash
sudo -n docker run --rm -i --network none \
  "${GPU_ARGS[@]}" \
  --user "$(id -u):$(id -g)" \
  --entrypoint python \
  --env EXPECTED_GPU_MODEL="$EXPECTED_GPU_MODEL" \
  "$IMAGE" - > "$AUDIT/gpu-smoke.json" <<'PY'
import json, os, torch
expected = os.environ['EXPECTED_GPU_MODEL']
assert torch.cuda.is_available(), 'No usable accelerator runtime'
assert torch.cuda.device_count() == 8, 'Expected the whole eight-GPU node'
if expected == 'MI355X':
    assert torch.version.hip is not None, 'Expected ROCm PyTorch'
else:
    assert expected == 'B300' and torch.version.cuda is not None and torch.version.hip is None
results = []
with torch.inference_mode():
    for i in range(8):
        name = torch.cuda.get_device_name(i)
        assert expected in name, (i, name)
        device = f'cuda:{i}'
        x = torch.randn((1024, 1024), device=device, dtype=torch.bfloat16)
        y = x @ x.T
        q = torch.randn((1, 2, 16, 64), device=device, dtype=torch.bfloat16)
        z = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.cuda.synchronize(i)
        assert bool(torch.isfinite(y).all().item())
        assert bool(torch.isfinite(z).all().item())
        results.append({'index': i, 'name': name,
                        'memory_bytes': torch.cuda.get_device_properties(i).total_memory})
        del x, y, q, z
print(json.dumps({'passed': True, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                  'hip': torch.version.hip, 'gpus': results}, indent=2))
PY
cat "$AUDIT/gpu-smoke.json"
```

No CPU fallback, host driver install, or result overwrite is allowed to rescue this test. If it fails, preserve its output and report the blocker. If the selected image uses an absolute Python executable path, substitute that verified path for `--entrypoint python`.

Next, exercise **both native parsers** on a small known schema: compile, construct a mask, apply it to real GPU logits, consume tokens, stop correctly, validate the completed JSON independently, and check timing events. Verify one tiny real-model prefill/decode path as well. Test unsupported schema reporting separately from runtime/platform failure. None of these smoke tests are main-study accuracy samples.

## 7. Reproduce the study and avoid another disk failure

| Axis | Configuration |
|---|---|
| Workload | Existing 44-case manifest: 24 stress + 20 easier cases, source assertions unchanged |
| Models | Qwen3-8B; Qwen3-14B; Mistral-7B-Instruct-v0.3; Mistral-Small-24B-Instruct-2501; existing immutable revisions |
| Modes | Unconstrained; XGrammar; strict llguidance |
| Reasoning | On; final output alone is constrained. Qwen native thinking; Mistral prompted scratchpad, labeled separately |
| Sampling | Temperature 0.6, top-p 0.95, top-k 20; one recorded internal seed, no seed sweep |
| Limits | 4,096 reasoning + 4,096 final tokens; 600 seconds/request; context-fit check before measurements |
| Execution | BF16, SDPA, batch size one, one measured request/GPU at a time |
| Parallelism | Up to eight independent GPU workers; all modes for a model/schema block stay on the same GPU |
| CPU | Eight compiler/model CPU threads per GPU; non-overlapping affinity when sufficient cores exist |
| Main grid | **44 × 4 × 3 = 528 first-attempt records**; no warm pass, retries, repair, LMQL, or custom filler |
| Scoring | Original-schema validation with the existing format policy; separate syntax, schema, incompleteness, and parser rejection outcomes |
| Timing | Compilation/setup, prefill, reasoning/final decode, GPU model time, mask host overhead, first-token and total latency |

Manifest: `experiments/specs/structured_generation_headroom/suite44/tasks.json`. Keep evaluator-only examples out of model prompts. Never weaken a schema to make a backend compile. Report easier/stress groups and parser coverage separately, and compare paired timings within each model/GPU.

Use `headroom44_model_files.py`'s **indexed weight-file selection**, not a wildcard. Required Transformers weight files total approximately **107.56 GB**; wildcard downloading previously requested **169.20 GB** by duplicating Mistral consolidated checkpoints. Require missing-download bytes + at least 20 GiB reserve on the actual cache filesystem, plus sufficient separate space for dependencies, containers and raw outputs. Download once into `~/experiment/data/huggingface` and share the read-only model cache across workers.

**Do not invoke its current automatic cache-pruning behavior on this node without asking.** It was designed for our failed RunPod cache. National Compute's no-deletion constraint takes precedence: adapt it to use a fresh cache or report conflicts/space shortages. Do not remove an existing download/result to free space automatically. Use public downloads without credentials; if authentication unexpectedly becomes necessary, stop and ask for a secure method rather than embedding a token.

If fewer than 64 usable CPU threads are assigned, reduce concurrent workers or report the tradeoff; do not silently oversubscribe eight eight-thread workers. The whole node may still bill for all eight GPUs. Record actual CPU/GPU affinity and physical GPU identity. NVIDIA workers set `CUDA_VISIBLE_DEVICES`; AMD workers use one verified ROCm visibility mechanism (for example `ROCR_VISIBLE_DEVICES`) and clear conflicting inherited masks, avoiding double device filtering. Each worker then uses its own logical GPU 0.

Run the existing 42-case pilot first, distributed over the available workers. Verify sealed raw artifacts and timing/scoring invariants **on the Mac**. Only then forecast the full run, reserve time for final transfers, and launch all 528 main records under the same frozen contract. Pilot results do not replace main-study samples. Do not pool these measurements with Vista or RunPod results as if hardware and runtime were identical.

## 8. Reproducible launcher and persistence requirements

The separate `scripts/execute_headroom44_nationalcompute.sh` launcher and copied platform adapter now exist. Their execution contract is:

- Validate the recorded GPU family, container digest, available CPU/RAM/disk and lease/workload deadlines. No provider API calls or node lifecycle actions.
- Bind `~/experiment/src` read-only at `/experiment/src`; bind only the project's `data`, `outputs` and `logs` directories read-write. Do not mount credentials, host home, or Docker socket.
- Choose the tested CUDA/ROCm device flags. Use no published ports and no network during measured work. All required files must already be cached.
- Freeze source, model revisions, schema/representation hashes, dependencies, platform/driver information, settings, worker assignment and input provenance.
- Create a unique UTC run ID; fail if its output/log paths already exist. Use separate pilot/full IDs.
- Save raw worker results under `~/experiment/outputs/<RUN_ID>/worker-<i>/` and logs under `~/experiment/logs/<RUN_ID>/`. No measurements live only inside a container filesystem.
- Each final attempt file is atomic and written once. Use immutable numbered/timestamped status snapshots and a once-only sealed final manifest rather than overwriting published results. The copied runner writes immutable status snapshots and publishes `run_manifest.json` once, after completion.
- Print useful stage/model/schema/mode progress. Count proposed/generated work, retain all failures and compiler warnings, and check GPU event accounting. Do not count host fallback time as GPU time.
- Stop starting requests before the workload deadline with room for a bounded request and backup. Stop only our workload/containers if necessary; never release or shut down the node.
- Seal each completed worker with `artifact_inventory.json` and `SHA256SUMS`. Keep failed/partial workers, logs and successful immutable records.

Implemented ROCm environment contract: `PHASE=smoke|setup|pilot|full`, unique `RUN_ID`, user-built `IMAGE`, and `WORKLOAD_STOP_AT`/`LEASE_END_EPOCH`. Eight workers are fixed for this eight-MI355X copy. These are non-secret values. After supplying actual lease details and building the image, launch each phase in a distinct tmux session:

```bash
# Set RUN_ID, PHASE, IMAGE and both deadlines to actual reviewed values.
SESSION="headroom-${RUN_ID}"
tmux new-session -d -s "$SESSION" -c "$HOME/experiment/src" \
  "env RUN_ID='$RUN_ID' PHASE='$PHASE' IMAGE='$IMAGE' WORKLOAD_STOP_AT='$WORKLOAD_STOP_AT' LEASE_END_EPOCH='$LEASE_END_EPOCH' bash scripts/execute_headroom44_nationalcompute.sh"
tmux attach -t "$SESSION"
# Detach without stopping work: Ctrl-b, then d.
```

If tmux is absent, use `nohup` with an explicit log/PID file in a new run directory; do not install host packages just for a multiplexer. A reconnect must inspect existing process/container state and recorded completed IDs, not launch a duplicate study. Never rerun completed attempts under the same IDs or overwrite a partial run to hide a failure.

## 9. Copy outputs to the Mac before the lease ends

All commands below run **on the Mac**. Replace `PUBLIC_IP` and `RUN_ID` with real values. Use a fresh staging destination, not an existing authoritative result directory:

```bash
PUBLIC_IP='<PUBLIC_IP>'
RUN_ID='<ACTUAL_RUN_ID>'
REPO='/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research'
STAGE="$REPO/experiments/results/.national-compute-${RUN_ID}"
mkdir "$STAGE"
```

During execution, repeatedly copy **only immutable completed attempt records**. The temporary partial directory permits interrupted transfers to resume without publishing incomplete final filenames; existing final files are not overwritten:

```bash
rsync -av --ignore-existing --partial-dir=.rsync-partial \
  --include='*/' --include='final.json' --exclude='*' \
  -e 'ssh -p 22 -o ForwardAgent=no' \
  "ubuntu@${PUBLIC_IP}:experiment/outputs/${RUN_ID}/" "$STAGE/"
```

After workers seal, retrieve their full directories, including inventories and final manifests, into the same staging tree. Previously copied immutable records must have identical hashes:

```bash
rsync -av --ignore-existing --partial-dir=.rsync-partial \
  -e 'ssh -p 22 -o ForwardAgent=no' \
  "ubuntu@${PUBLIC_IP}:experiment/outputs/${RUN_ID}/" "$STAGE/"
```

Take logs into a **fresh snapshot directory** so existing log copies are not overwritten:

```bash
LOG_STAGE="${STAGE}/logs-snapshot-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$LOG_STAGE"
rsync -av --ignore-existing --partial-dir=.rsync-partial \
  -e 'ssh -p 22 -o ForwardAgent=no' \
  "ubuntu@${PUBLIC_IP}:experiment/logs/${RUN_ID}/" "$LOG_STAGE/"
```

Alternative for a one-off complete copy, into a fresh destination only:

```bash
COPY="$REPO/experiments/results/.national-compute-scp-${RUN_ID}-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$COPY"
scp -P 22 -o ForwardAgent=no -r \
  "ubuntu@${PUBLIC_IP}:experiment/outputs/${RUN_ID}" "$COPY/"
```

Verify each sealed worker locally:

```bash
cd "$REPO"
for worker in "$STAGE"/worker-*; do
  .venv-structured-gen/bin/python benchmarking/setup/finalize_headroom_results.py "$worker" --verify
done
```

Then merge **only a complete, verified, disjoint worker union**, using the existing merger, into a fresh canonical `experiments/results/<RUN_ID>` directory. Seal it locally and run the independent headroom analyzer. The National Compute adapter must preserve the expected manifest contract, and its new platform/timing invariants must pass before publication. Require all **528 main IDs exactly once**, correct models/modes/revisions, independent scores, budgets, reasoning boundaries and timing counters. Partial backups remain labeled partial; do not create a successful aggregate from incomplete data.

Do not use `rsync --delete`, replace an existing result directory, or delete remote outputs. Do not run final graphs on the GPU node. Publish local analysis and the results website on the Mac only, including raw attempt links, coverage, error taxonomy and timing tables.

Schedule frequent SSH backups (for example every few minutes from the active Mac controller) and a final transfer with at least 30 minutes reserved before the known lease end. Immediate preemption can still lose untransferred data; there is no guaranteed recovery from an ephemeral disk. Report completion only after local integrity and analysis checks pass. Leave the node running and give the user its remaining lease/credit status; **the user decides when to release it**.

## Active lease: 2026-11-12

- Node: `ubuntu@160.211.36.75`, SSH identity `~/.ssh/nc_mi355x` (key stays on Mac; never copied). Passwordless sudo verified.
- Assigned/observed: eight AMD Instinct MI355X GPUs, 288 GiB advertised per GPU; 2.7 TiB host RAM, 236 available CPU affinity threads. All eight devices passed actual BF16 matmul/SDPA and upstream XGrammar HIP mask smoke tests.
- Lease ends **2026-11-13 00:01 UTC** (6:01 PM Central on November 12). Compute cutoff **2026-11-12 23:31 UTC** (5:31 PM Central). User explicitly authorized building this image on the node, without publication, overriding the manual-build project policy for this session.
- Image: `headroom44-rocm:prepared`, immutable ID `sha256:ad3d2b6a38e868e25d01073a9e9a6d4ff608705f94e4aad6d88607fc7ab41b34`; base digest `sha256:ae8080c7b5dd37fadcaf86caf0c9bed628b49b471b90608bdcddb797d5d5be38`.
- Observed stack: PyTorch `2.8.0+rocm7.0.2.lw.git245bf6ed`, HIP `7.0.51831-7c9236b16`; host ROCm installation 7.2.0. Transformers/XGrammar/llguidance/jsonschema pins retained and `pip check` passed.
- `~/experiment/data` points to a new dedicated `/scratch/headroom44-ubuntu-20261112T2015` directory on the existing 14 TB NVMe filesystem. No formatting, new mount, daemon changes, driver changes or host package installs. Home's 87 GiB free space is insufficient for all weights.
- Source and all 44 schema files staged; frozen task SHA-256 verified. First image attempt caught an incorrect source path; corrected staging and built successfully on the second attempt. Both build logs preserved.
- Eight-device smoke run: `20261112T201800Z__structured_generation_headroom_smoke`; logs under `~/experiment/logs/<run-id>/`.
- Mac controller: `scripts/control_headroom44_nationalcompute.py`. It runs setup → 42-cell pilot → sealed retrieval/independent Mac analysis → feasibility projection → pilot approval → 528-cell full → sealed retrieval/independent Mac analysis. Each remote phase uses tmux. Completed immutable records are rsynced to a fresh `.national-compute-<run-id>` staging directory every 30 seconds; complete verified cohorts are merged to the usual timestamped results directories, which the Mac results website discovers.
- Model setup run: `20261112T201919Z__structured_generation_headroom_setup`. No LMQL or filler runs. No warm repeat.
- The earlier Vista first batch (`1139708`) started while this node was being prepared. Its Mac submission controller was stopped to prevent automatic duplicate second/third/fourth batch allocations. The already-running first batch and its raw data were left intact; do not pool it with this AMD cohort.
- Lease termination remains the user's responsibility. The controller never releases, reboots or shuts down this node.

Pilot launch note: `20261112T202535Z__structured_generation_headroom_pilot` stopped before model loading because sudo stripped Docker environment values. No inference attempts ran. The launcher now passes explicit values. Fresh pilot: `20261112T202638Z__structured_generation_headroom_pilot`; earlier logs/results retained.

Verified pilot completed at 20:35 UTC: **42/42 cells**, 28 valid, 9 schema errors, 2 incomplete outputs, 3 unsupported schema rejections, **zero runtime failures**. All original scores recomputed on the Mac and GPU event accounting passed. Canonical pilot: `experiments/results/20261112T202638Z__structured_generation_headroom_pilot`.

Full run launched at 20:35 UTC: `20261112T203524Z__structured_generation_headroom_full`, **528 cells across eight workers**. Pilot-based projection: slowest worker approximately 3,243 seconds (54 minutes), including 25% margin and loading allowance; harder unseen schemas remain a source of uncertainty. Controller stdout/stderr: `/tmp/nationalcompute-headroom44-controller-02.log` on the Mac. Remote per-worker logs and immutable outputs are under `~/experiment/logs/<run-id>/` and `~/experiment/outputs/<run-id>/`.

### Full study completed and verified

Completed **2026-11-12 21:17 UTC** (3:17 PM Central), run `20261112T203524Z__structured_generation_headroom_full`. **528/528 primary records** retrieved, eight worker inventories verified, canonical raw dataset sealed, all scores independently recomputed and GPU timing accounting verified on the Mac. **Zero runtime failures**. Full wall time: **41.8 minutes**; initial successful host connection through final analysis took approximately **64 minutes**.

Canonical artifacts: `experiments/results/20261112T203524Z__structured_generation_headroom_full/`; plots `analysis/cohort_performance.png`, `analysis/performance.png`, `analysis/timing.png`; stage timings `analysis/stage_timings.csv` (528 records); full error taxonomy `analysis/error_taxonomy.json`. The localhost results website catalog and its 528-row timing download were checked. Plots were generated from verified Mac artifacts; the conformance plot was visually reviewed.

Totals: 369 valid, 50 schema-invalid, 8 invalid JSON, 39 incomplete final outputs, 14 incomplete reasoning outputs, 48 compiler rejections. By mode: unconstrained 122/176 valid, XGrammar 138/176 valid, llguidance 109/176 valid. All 48 llguidance rejections correspond to 12 unique schemas across four models; accepted but unfinished generations remain separate from schema errors.

All experiment containers have exited. Remote raw artifacts remain intact. The machine was **not released, rebooted, reimaged or shut down**; its lease still ends at November 13 00:01 UTC. No automatic release action is scheduled. The user may reuse the remaining leased time.
