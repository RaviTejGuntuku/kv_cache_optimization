# syntax=docker/dockerfile:1
#
# Vista Grace/Hopper nodes require linux/arm64. RunPod x86 H100 nodes require
# linux/amd64. Example for Vista:
#   docker buildx build --platform linux/arm64 -t <registry>/kv-cache-research:vista-cu128 --push .
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.06-py3
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_CONSTRAINT= \
    HF_HOME=/scratch/hf_home \
    TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
    HF_DATASETS_CACHE=/scratch/hf_home/datasets \
    MPLCONFIGDIR=/tmp/matplotlib \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    CUDA_HOME=/usr/local/cuda \
    BUILD_WITH_CUDA=1 \
    LMCACHE_CUDA_MAJOR=12 \
    TORCH_CUDA_ARCH_LIST=9.0 \
    ENABLE_CXX11_ABI=1 \
    MAX_JOBS=1 \
    NVCC_THREADS=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.0.0

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    curl \
    git \
    git-lfs \
    openssh-client \
    pkg-config \
    rsync \
    tmux \
    vim \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-vista-container.txt /tmp/requirements-vista-container.txt
COPY external/lmcache /tmp/lmcache-src

ARG TORCH_VERSION=2.9.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

RUN python -m pip install --upgrade \
        pip \
        "setuptools>=77.0.3,<81.0.0" \
        wheel \
        "packaging==24.2" \
        ninja \
        setuptools_scm \
    && python -m pip install --index-url "${TORCH_INDEX_URL}" \
        "torch==${TORCH_VERSION}" "torchvision==0.24.0" "torchaudio==2.9.0" \
    && python -m pip install -r /tmp/requirements-vista-container.txt \
    && python -m pip install --no-build-isolation --no-deps /tmp/lmcache-src

RUN python -m pip install sortedcontainers

RUN python - <<'PY'
import torch
import lmcache.c_ops as c_ops

assert torch.__version__.startswith("2.9.0"), torch.__version__
assert torch.version.cuda is not None, torch.__version__
assert hasattr(c_ops, "multi_layer_kv_transfer")
print("LMCache CUDA extension build verified")
PY

COPY benchmarking /workspace/benchmarking

RUN python /workspace/benchmarking/setup/patch_vllm_for_lmcache_cacheblend.py \
    && python /workspace/benchmarking/setup/patch_vllm_queue_metrics.py

COPY scripts /workspace/scripts
COPY docs /workspace/docs
COPY experiments/specs /workspace/experiments/specs
COPY datasets/README.md /workspace/datasets/README.md
COPY generated/README.md /workspace/generated/README.md
COPY README.md AGENTS.md CLAUDE.md DESIGN.MD /workspace/

ENV PYTHONPATH=/workspace

CMD ["/bin/bash"]
