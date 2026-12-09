#!/usr/bin/env bash

# Source this file from a Vista Slurm launcher before invoking Apptainer.

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This launcher must run inside a Vista Slurm allocation." >&2
  exit 1
fi
if [[ -z "${SCRATCH:-}" || ! -d "$SCRATCH" ]]; then
  echo "Vista SCRATCH is unset or inaccessible: ${SCRATCH:-<unset>}" >&2
  exit 1
fi

APPTAINER_BIN="${APPTAINER_BIN:-/opt/apps/tacc-apptainer/1.4.1/bin/apptainer}"
IMAGE="${IMAGE:-$SCRATCH/containers/kv-cache-asap-prefetch_sglang-454228e-runtime-v2.sif}"
IMAGE_URI="${IMAGE_URI:-docker://ravitejg/kv-cache-asap-prefetch@sha256:bda67b328e34c525a168c6b9f4eb61d767396ac8b0861f5d0b047b329e6813b1}"
REQUIRE_IMAGE_SHA256="${REQUIRE_IMAGE_SHA256:-0}"
REPO_ROOT="${REPO_ROOT:-$SCRATCH/kv_cache_research}"
APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$SCRATCH/apptainer_cache}"
APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$SCRATCH/apptainer_tmp/$SLURM_JOB_ID}"
# These must be exported before `apptainer pull`; otherwise Apptainer falls
# back to ~/.apptainer/cache and can exhaust the user's /home1 quota while
# converting the OCI layers to a SIF.
export APPTAINER_CACHEDIR APPTAINER_TMPDIR
export TMPDIR="${TMPDIR:-$APPTAINER_TMPDIR}"

if [[ ! -x "$APPTAINER_BIN" ]]; then
  echo "Apptainer executable not found: $APPTAINER_BIN" >&2
  echo "Set APPTAINER_BIN to the installed Vista binary and resubmit." >&2
  exit 1
fi
if [[ "$REQUIRE_IMAGE_SHA256" != "0" && "$REQUIRE_IMAGE_SHA256" != "1" ]]; then
  echo "REQUIRE_IMAGE_SHA256 must be 0 or 1." >&2
  exit 1
fi
if [[ "$REQUIRE_IMAGE_SHA256" == "1" ]]; then
  if [[ ! -f "$IMAGE" ]]; then
    echo "Published container image is missing: $IMAGE" >&2
    exit 1
  fi
  if [[ ! -f "${IMAGE}.sha256" ]]; then
    echo "Published container checksum is missing: ${IMAGE}.sha256" >&2
    exit 1
  fi
fi
required_repo_files=(
  "$REPO_ROOT/scripts/execute_asap_prefetch_study_on_allocated_vista.sh"
  "$REPO_ROOT/benchmarking/setup/validate_asap_prefetch_runtime.py"
  "$REPO_ROOT/benchmarking/setup/validate_asap_prefetch_results.py"
  "$REPO_ROOT/containers/lmcache_asap_prefetch.yaml"
)
for required_file in "${required_repo_files[@]}"; do
  if [[ ! -r "$required_file" ]]; then
    echo "Required synced repository file is missing: $required_file" >&2
    exit 1
  fi
done

mkdir -p \
  "$(dirname "$IMAGE")" \
  "$APPTAINER_CACHEDIR" \
  "$APPTAINER_TMPDIR" \
  "$SCRATCH/hf_home/hub" \
  "$SCRATCH/hf_home/xdg" \
  "$SCRATCH/asap_prefetch_results"

echo "Apptainer cache filesystem:"
df -h "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$IMAGE" 2>/dev/null || true

image_lock_held=0
if command -v flock >/dev/null 2>&1; then
  exec 9>"${IMAGE}.lock"
  flock 9
  image_lock_held=1
else
  echo "flock is unavailable; using unique temporary image plus atomic rename." >&2
fi

if [[ -f "$IMAGE" ]] && ! "$APPTAINER_BIN" inspect "$IMAGE" >/dev/null 2>&1; then
  invalid_image="${IMAGE}.invalid.${SLURM_JOB_ID}"
  echo "Existing image is invalid; preserving it at $invalid_image" >&2
  mv "$IMAGE" "$invalid_image"
fi

if [[ ! -f "$IMAGE" ]]; then
  image_tmp="${IMAGE}.partial.${SLURM_JOB_ID}.sif"
  echo "Container image is absent; pulling $IMAGE_URI"
  echo "Destination: $IMAGE"
  rm -f "$image_tmp"
  if ! "$APPTAINER_BIN" pull "$image_tmp" "$IMAGE_URI"; then
    rm -f "$image_tmp"
    echo "Container pull failed. Confirm that $IMAGE_URI exists and is readable." >&2
    exit 1
  fi
  if ! "$APPTAINER_BIN" inspect "$image_tmp" >/dev/null; then
    rm -f "$image_tmp"
    echo "Pulled container failed Apptainer inspection: $IMAGE_URI" >&2
    exit 1
  fi
  mv "$image_tmp" "$IMAGE"
fi

"$APPTAINER_BIN" inspect "$IMAGE" >/dev/null
if [[ "$REQUIRE_IMAGE_SHA256" == "1" ]]; then
  (
    cd "$(dirname "$IMAGE")"
    sha256sum -c "$(basename "$IMAGE").sha256"
  )
fi
if [[ "$image_lock_held" == "1" ]]; then
  flock -u 9
  exec 9>&-
fi

export APPTAINER_BIN IMAGE IMAGE_URI REPO_ROOT REQUIRE_IMAGE_SHA256

printf 'Apptainer: %s\n' "$APPTAINER_BIN"
printf 'Image: %s\n' "$IMAGE"
printf 'Repository: %s\n' "$REPO_ROOT"
