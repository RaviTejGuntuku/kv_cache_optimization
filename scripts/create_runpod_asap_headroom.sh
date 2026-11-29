#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GUARD_ENV="${RUNPOD_GUARD_ENV:-/Users/tejguntuku/.runpod_idle_guard/kv_cache.env}"

# Source credentials and general lifecycle settings first, then narrow only the
# node requirements for this study.
# shellcheck disable=SC1090
source "$GUARD_ENV"
export RUNPOD_CREATE_GPU_TYPES="NVIDIA H100 80GB HBM3"
export RUNPOD_CREATE_MIN_RAM_PER_GPU=96
export RUNPOD_CREATE_MIN_VCPU_PER_GPU=8

exec "$REPO_ROOT/scripts/runpod_idle_guard.sh" \
  --create \
  "$@"
