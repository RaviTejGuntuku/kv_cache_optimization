#!/usr/bin/env bash
set -Eeuo pipefail

trap 'status=$?; printf "RunPod ASAP runtime preparation failed (exit=%s line=%s command=%s)\n" "$status" "$LINENO" "$BASH_COMMAND" >&2' ERR

REPO_ROOT="${RUNPOD_REMOTE_ROOT:-/root/kv_cache_research}"
VENV_ROOT="${ASAP_VENV_ROOT:-/opt/asap-venv}"
SGLANG_ROOT="${ASAP_SGLANG_ROOT:-/opt/sglang}"
LMCACHE_ROOT="${ASAP_LMCACHE_ROOT:-/opt/lmcache}"
SGLANG_REVISION=454228e071aa906fe3cbf56deb40e52986bce08a
LMCACHE_REVISION=cfb5c52ae12bc9df39c77422c46212c46fa2d332

required=(
  "$REPO_ROOT/containers/patches/sglang_asap_prefetch.patch"
  "$REPO_ROOT/containers/patches/0001-Trace-exact-prefill-and-KV-demand-state.patch"
  "$REPO_ROOT/containers/patches/0001-Trace-HiCache-write-buffer-occupancy.patch"
  "$REPO_ROOT/containers/patches/0001-Add-research-only-device-KV-demotion-control.patch"
  "$REPO_ROOT/containers/patches/0001-Evict-LMCache-KV-after-synchronizing-stores.patch"
  "$REPO_ROOT/containers/patches/lmcache_sglang_nested_kv.patch"
  "$REPO_ROOT/containers/lmcache_asap_prefetch.yaml"
  "$REPO_ROOT/benchmarking/setup/validate_asap_prefetch_runtime.py"
)
for path in "${required[@]}"; do
  [[ -r "$path" ]] || { echo "Required synced file is missing: $path" >&2; exit 1; }
done
command -v nvidia-smi >/dev/null
command -v python3.11 >/dev/null
command -v git >/dev/null

runtime_ready() {
  [[ -x "$VENV_ROOT/bin/python" ]] || return 1
  [[ "$(git -C "$SGLANG_ROOT" rev-parse HEAD~8 2>/dev/null || true)" == "$SGLANG_REVISION" ]] || return 1
  [[ "$(git -C "$LMCACHE_ROOT" rev-parse HEAD 2>/dev/null || true)" == "$LMCACHE_REVISION" ]] || return 1
  CC=/usr/bin/gcc CXX=/usr/bin/g++ WORKSPACE_ROOT="$REPO_ROOT" \
    PYTHONPATH="$REPO_ROOT:$SGLANG_ROOT/python" \
    "$VENV_ROOT/bin/python" "$REPO_ROOT/benchmarking/setup/validate_asap_prefetch_runtime.py" \
    >/dev/null 2>&1
}

if runtime_ready; then
  echo "Pinned ASAP runtime is already valid."
  exit 0
fi

echo "Installing the pinned SGLang/HiCache and LMCache runtime."
rm -rf -- "$VENV_ROOT" "$SGLANG_ROOT" "$LMCACHE_ROOT"
python3.11 -m venv "$VENV_ROOT"
"$VENV_ROOT/bin/python" -m pip install --upgrade pip 'setuptools>=77,<81' wheel

mkdir "$SGLANG_ROOT"
git -C "$SGLANG_ROOT" init
git -C "$SGLANG_ROOT" remote add origin https://github.com/sgl-project/sglang.git
git -C "$SGLANG_ROOT" fetch --depth=1 origin "$SGLANG_REVISION"
git -C "$SGLANG_ROOT" checkout --detach FETCH_HEAD
git -C "$SGLANG_ROOT" config user.name "KV Cache Research Build"
git -C "$SGLANG_ROOT" config user.email "kv-cache-build@localhost"
git -C "$SGLANG_ROOT" am "$REPO_ROOT/containers/patches/sglang_asap_prefetch.patch"
git -C "$SGLANG_ROOT" am \
  "$REPO_ROOT/containers/patches/0001-Trace-exact-prefill-and-KV-demand-state.patch"
git -C "$SGLANG_ROOT" am \
  "$REPO_ROOT/containers/patches/0001-Trace-HiCache-write-buffer-occupancy.patch"
git -C "$SGLANG_ROOT" am \
  "$REPO_ROOT/containers/patches/0001-Add-research-only-device-KV-demotion-control.patch"
git -C "$SGLANG_ROOT" am \
  "$REPO_ROOT/containers/patches/0001-Evict-LMCache-KV-after-synchronizing-stores.patch"

mkdir "$LMCACHE_ROOT"
git -C "$LMCACHE_ROOT" init
git -C "$LMCACHE_ROOT" remote add origin https://github.com/LMCache/LMCache.git
git -C "$LMCACHE_ROOT" fetch --depth=1 origin "$LMCACHE_REVISION"
git -C "$LMCACHE_ROOT" checkout --detach FETCH_HEAD
git -C "$LMCACHE_ROOT" apply "$REPO_ROOT/containers/patches/lmcache_sglang_nested_kv.patch"

env -u PIP_CONSTRAINT "$VENV_ROOT/bin/python" -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  -e "$SGLANG_ROOT/python"
"$VENV_ROOT/bin/python" -m pip install 'kernels==0.14.1'
MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=9.0 LMCACHE_CUDA_MAJOR=12 \
  env -u PIP_CONSTRAINT "$VENV_ROOT/bin/python" -m pip install \
  --no-build-isolation -e "$LMCACHE_ROOT"
"$VENV_ROOT/bin/python" -m pip install \
  'smg-grpc-servicer==0.5.0' \
  'grpcio-reflection==1.78.0' \
  'grpcio-health-checking==1.78.0'
"$VENV_ROOT/bin/python" -m pip check

export CC=/usr/bin/gcc CXX=/usr/bin/g++
export WORKSPACE_ROOT="$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$SGLANG_ROOT/python"
"$VENV_ROOT/bin/python" "$REPO_ROOT/benchmarking/setup/validate_asap_prefetch_runtime.py"
echo "Pinned ASAP runtime is ready."
