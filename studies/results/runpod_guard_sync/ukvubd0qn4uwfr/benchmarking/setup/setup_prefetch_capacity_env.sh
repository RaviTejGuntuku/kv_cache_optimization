#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv-mvp}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade \
  pip setuptools wheel packaging ninja setuptools_scm
"$VENV_DIR/bin/python" -m pip install vllm==0.11.0
"$VENV_DIR/bin/python" -m pip install transformers==4.57.1

export PATH="$VENV_DIR/bin:$CUDA_HOME/bin:$PATH"
export CUDA_HOME
export BUILD_WITH_CUDA=1
export LMCACHE_CUDA_MAJOR=12
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.0.0
"$VENV_DIR/bin/python" -m pip install \
  --no-deps --force-reinstall --no-build-isolation -e "$ROOT_DIR/external/lmcache"

"$VENV_DIR/bin/python" -c '
import transformers
import vllm
import lmcache.c_ops as c_ops
assert vllm.__version__ == "0.11.0", vllm.__version__
assert transformers.__version__ == "4.57.1", transformers.__version__
assert hasattr(c_ops, "multi_layer_kv_transfer")
print("Prefetch environment ready with native LMCache CUDA ops")
'
"$VENV_DIR/bin/python" "$ROOT_DIR/benchmarking/setup/patch_vllm_for_lmcache_cacheblend.py"
"$VENV_DIR/bin/python" "$ROOT_DIR/benchmarking/setup/patch_vllm_queue_metrics.py"
