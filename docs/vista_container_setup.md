# Vista Container Setup

This document describes the Docker-to-Apptainer workflow for running the KV cache experiments on TACC Vista.

Vista does not provide Docker to regular users. Build the Docker image on a machine where Docker is available, push it to a registry, then pull it on Vista as an Apptainer `.sif` image.

## Build and Push the Docker Image

From the repository root on your local machine or another Docker build host:

```bash
docker buildx build \
  --platform linux/arm64 \
  -t <registry-user>/kv-cache-research:vista-cu128 \
  --push .
```

Vista uses ARM CPUs, so `--platform linux/arm64` is required. The default image uses an NVIDIA PyTorch base image and installs the CUDA 12.8 PyTorch 2.9.0 wheel stack plus the project runtime dependencies in `requirements-vista-container.txt`.

If the default base image needs to change, override it:

```bash
docker buildx build \
  --platform linux/arm64 \
  --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:25.08-py3 \
  -t <registry-user>/kv-cache-research:vista-cu128 \
  --push .
```

## Pull on Vista

Start from a compute node or an interactive session. Apptainer is not meant to be used from the login node.

```bash
idev -p gh -N 1 -n 1 -t 1:00:00
module load tacc-apptainer

mkdir -p "$SCRATCH/containers" "$SCRATCH/apptainer_cache"
export APPTAINER_CACHEDIR="$SCRATCH/apptainer_cache"

apptainer pull \
  "$SCRATCH/containers/kv-cache-research_vista-cu128.sif" \
  docker://<registry-user>/kv-cache-research:vista-cu128
```

Use a private registry only if you have already configured Vista-side registry authentication.

## Smoke Test

```bash
cd "$SCRATCH/kv_cache_research"

apptainer exec --nv \
  --bind "$PWD:/workspace" \
  --bind "$SCRATCH:/scratch" \
  --env PYTHONPATH=/workspace \
  "$SCRATCH/containers/kv-cache-research_vista-cu128.sif" \
  python - <<'PY'
import torch
import transformers
import vllm

print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY
```

## Generate Workloads

The image includes the project code, but for normal Vista runs bind the synced repository so generated datasets and results land in `$SCRATCH/kv_cache_research`.

```bash
apptainer exec --nv \
  --bind "$PWD:/workspace" \
  --bind "$SCRATCH:/scratch" \
  --env PYTHONPATH=/workspace \
  "$SCRATCH/containers/kv-cache-research_vista-cu128.sif" \
  bash -lc 'cd /workspace && python benchmarking/workload_generators/generate_empirical_headroom_workloads.py'
```

## Submit a Slurm Run

Edit the account/partition settings if your reservation requires them, then submit:

```bash
IMAGE="$SCRATCH/containers/kv-cache-research_vista-cu128.sif" \
REPO_ROOT="$SCRATCH/kv_cache_research" \
SYSTEM=vllm_apc \
MODEL=Qwen/Qwen2.5-7B-Instruct \
BUNDLE_ROOT=datasets/processed/empirical_headroom/shared_prefix_64x16 \
REQUEST_LIMIT=16 \
sbatch containers/vista_empirical_headroom.slurm
```

For an interactive equivalent:

```bash
apptainer exec --nv \
  --bind "$PWD:/workspace" \
  --bind "$SCRATCH:/scratch" \
  --env PYTHONPATH=/workspace \
  "$SCRATCH/containers/kv-cache-research_vista-cu128.sif" \
  bash -lc 'cd /workspace && SYSTEM=vllm_apc MODEL=Qwen/Qwen2.5-7B-Instruct BUNDLE_ROOT=datasets/processed/empirical_headroom/shared_prefix_64x16 REQUEST_LIMIT=16 SKIP_VENV_ACTIVATE=1 benchmarking/setup/run_empirical_headroom_pilot.sh'
```

## Important Notes

- Do not install packages interactively inside the Apptainer container on Vista. Edit `Dockerfile` or `requirements-vista-container.txt`, rebuild, push, and pull a new `.sif`.
- Keep model caches, datasets, and results outside the image. The examples bind `$SCRATCH` and set Hugging Face cache paths under `/scratch/hf_home`.
- Use `--nv` for every GPU run. Without it, PyTorch may import successfully but will not see the GPU.
- The container does not replace Slurm. Slurm allocates the Vista node; Apptainer runs inside that allocation.
- The image uses packaged `vllm==0.11.2` and builds LMCache from the checked-out `external/lmcache` source. vLLM is pinned because it depends on `torch==2.9.0`, matching the CUDA 12.8 PyTorch wheel installed by the Dockerfile.
