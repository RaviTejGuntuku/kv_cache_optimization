#!/usr/bin/env bash
# One-node, one-shot Vista diagnostic. This script never submits an allocation.
set -euo pipefail
block() { printf 'BLOCKED: %s\n' "$*" >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || block 'Run only inside an authorized Vista GPU allocation; Apptainer is not loaded on login nodes.'
[[ "${SLURM_NNODES:-1}" == 1 ]] || block 'This pilot requires exactly one GH node.'
[[ -n "${SCRATCH:-}" ]] || block 'SCRATCH is not set.'
RUN_NAME="${RUN_NAME:?Set a unique timestamped pilot run name}"
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__headroom_unlimited_vista_(pilot|full_[0-9]+)$ ]] || block 'Unexpected timestamped run name.'
MODE="${MODE:-pilot}"
[[ "$MODE" == pilot || "$MODE" == full ]] || block 'MODE must be pilot or full.'
MODEL="${MODEL:-Qwen/Qwen3-14B}"
TASK="${TASK:-benchmark-stress-41}"
REPO_ROOT="$SCRATCH/kv_cache_research"
IMAGE="$SCRATCH/containers/kv-cache-research_vista-cu128.sif"
OUT_HOST="$SCRATCH/headroom_results/$RUN_NAME"
BUILD_HOST="$SCRATCH/headroom-builds/$RUN_NAME"
REQ=experiments/specs/structured_generation_headroom/requirements-smoke.txt
[[ -f "$IMAGE" ]] || block "Existing image missing: $IMAGE. Ask the user to supply the pinned image; do not build a replacement."
[[ -f "$REPO_ROOT/$REQ" ]] || block 'Synced repository requirements are missing.'
[[ -f "$REPO_ROOT/implementation/headroom_unlimited_vista.py" ]] || block 'Unlimited Vista runner has not been synced.'
[[ -f "$REPO_ROOT/experiments/specs/headroom_unlimited_vista/selection.json" ]] || block 'Frozen selection has not been synced.'
[[ ! -e "$OUT_HOST" && ! -e "$BUILD_HOST" ]] || block 'Run/build directory already exists. Do not retry a previously started measured attempt.'
REQ_HASH="$(sha256sum "$REPO_ROOT/$REQ" | cut -c 1-12)"
DEP_HOST="$SCRATCH/structured-generation-deps-$REQ_HASH"
PYTHON_PATH=/workspace
if [[ -d "$DEP_HOST" ]]; then
  PYTHON_PATH="/scratch/structured-generation-deps-$REQ_HASH:/workspace"
  printf 'STAGE dependency_overlay existing=%s\n' "$DEP_HOST"
else
  printf 'STAGE dependency_overlay absent=%s; testing image packages only, no installation\n' "$DEP_HOST"
fi
END_TEXT="$(squeue -h -j "$SLURM_JOB_ID" -o %e | head -n 1)"
END_EPOCH="$(date -d "$END_TEXT" +%s)" || block "Cannot determine allocation end from squeue: $END_TEXT"
DEADLINE="$((END_EPOCH-120))"
[[ "$DEADLINE" -gt "$(date +%s)" ]] || block 'Allocation has no time remaining after the 120-second data-save reserve.'
mkdir -p "$OUT_HOST" "$BUILD_HOST"
set +u
module load tacc-apptainer
set -u
cd "$REPO_ROOT"
TOOLCHAIN_ENV=()
if [[ -f "$SCRATCH/headroom-toolchain/READY" ]]; then
  printf 'STAGE scratch_toolchain ready=%s\n' "$SCRATCH/headroom-toolchain"
  TOOLCHAIN_ENV=(--env OPAMROOT=/scratch/headroom-toolchain/opam --env OPAMSWITCH=4.14.2
    --env CMAKE_PREFIX_PATH=/scratch/headroom-toolchain
    --env C_INCLUDE_PATH=/scratch/headroom-toolchain/include --env LIBRARY_PATH=/scratch/headroom-toolchain/lib
    --env PKG_CONFIG_PATH=/scratch/headroom-toolchain/lib/pkgconfig)
  export APPTAINERENV_PREPEND_PATH=/scratch/headroom-toolchain/bin:/scratch/headroom-toolchain/opam/4.14.2/bin
fi
container() {
  apptainer exec --nv --bind "$REPO_ROOT:/workspace" --bind "$SCRATCH:/scratch" \
    --env "PYTHONPATH=$PYTHON_PATH" --env PYTHONUNBUFFERED=1 \
    --env CC=/usr/bin/gcc --env CXX=/usr/bin/g++ --env AR=/usr/bin/ar --env RANLIB=/usr/bin/ranlib \
    --env CFLAGS= --env CXXFLAGS= --env CPPFLAGS= --env LDFLAGS= \
    --env HF_HOME=/scratch/hf_home --env TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
    --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=8 \
    --env "SCHEMA_COMPILER=/scratch/headroom-builds/$RUN_NAME/ocaml/default/compiler/compile.exe" \
    --env "SCHEMA_RUNTIME=/scratch/headroom-builds/$RUN_NAME/cpp/schema-runtime" \
    "${TOOLCHAIN_ENV[@]}" "$IMAGE" "$@"
}
STAGE=allocation_inventory
finish() {
  status=$?
  trap - EXIT
  printf '{"stage":"%s","exit_code":%s,"slurm_job_id":"%s","session_deadline":%s}\n' \
    "$STAGE" "$status" "$SLURM_JOB_ID" "$DEADLINE" > "$OUT_HOST/launcher-exit.json"
  container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom_results/$RUN_NAME" || status=2
  printf 'STAGE exit stage=%s status=%s raw=%s (sync and verify on Mac before analysis)\n' "$STAGE" "$status" "$OUT_HOST"
  exit "$status"
}
trap finish EXIT
check_time() { [[ "$(date +%s)" -lt "$DEADLINE" ]] || block 'Allocation deadline reached; no new stage will begin.'; }
printf 'STAGE allocation job=%s node=%s architecture=%s deadline=%s reserve_seconds=120\n' "$SLURM_JOB_ID" "$(hostname)" "$(uname -m)" "$DEADLINE"
[[ "$(uname -m)" == aarch64 ]] || block 'Expected ARM64 Grace Hopper; do not execute x86 native artifacts.'
printf '{"slurm_job_id":"%s","run_name":"%s","end_epoch":%s,"session_deadline":%s,"save_reserve_seconds":120,"image":"%s","overlay":"%s"}\n' \
  "$SLURM_JOB_ID" "$RUN_NAME" "$END_EPOCH" "$DEADLINE" "$IMAGE" "$DEP_HOST" > "$OUT_HOST/allocation.json"
STAGE=native_toolchain_inventory
printf 'STAGE %s (inside pinned image)\n' "$STAGE"
container bash -s <<'CONTAINER' 2>&1 | tee "$OUT_HOST/toolchain.log"
set -euo pipefail
missing=()
for tool in python opam cmake g++ make; do
  command -v "$tool" || missing+=("$tool")
done
if ((${#missing[@]})); then
  printf 'BLOCKED: Existing image lacks native build tools: %s\n' "${missing[*]}" >&2
  printf 'ACTION: Supply an approved ARM64 toolchain/prefix or ask the user to update the image. Required: OCaml, Dune >=3, ocamlfind, yojson, uutf, zarith, uri, CMake >=3.20, C++20 compiler, nlohmann_json >=3.12. No image/package installation was attempted.\n' >&2
  exit 2
fi
python --version
opam --version
cmake --version
g++ --version
for tool in ocamlc dune ocamlfind; do
  if ! opam exec -- sh -c 'command -v "$1"' _ "$tool"; then
    printf 'BLOCKED: %s missing in the active image opam switch; provide an ARM64 switch containing compiler dependencies.\n' "$tool" >&2
    exit 2
  fi
done
opam exec -- ocamlc -version
opam exec -- dune --version
if ! opam exec -- ocamlfind query yojson uutf zarith uri; then
  echo 'BLOCKED: Required OCaml libraries unavailable; supply yojson, uutf, zarith and uri in the active ARM64 switch.' >&2
  exit 2
fi
CONTAINER
check_time
STAGE=runtime_contract
printf 'STAGE %s\n' "$STAGE"
container bash -c 'cd /workspace && python -m benchmarking.setup.check_schema_stress_runtime --platform vista' 2>&1 | tee "$OUT_HOST/runtime-contract.log"
container python -c 'import importlib.metadata as m; import xgrammar; v=m.version("xgrammar"); print("xgrammar",v,flush=True); assert v=="0.2.8", "Need pinned xgrammar==0.2.8 in image or existing ARM64 overlay"' 2>&1 | tee "$OUT_HOST/xgrammar-contract.log"
check_time
STAGE=arm64_native_build
printf 'STAGE %s build=%s (isolated; no copied native binaries)\n' "$STAGE" "$BUILD_HOST"
container bash -s -- "/scratch/headroom-builds/$RUN_NAME" <<'CONTAINER' 2>&1 | tee "$OUT_HOST/native-build.log"
set -euo pipefail
build=$1
cd /workspace
opam exec -- dune build --root /workspace/implementation --build-dir "$build/ocaml" compiler/compile.exe
if ! cmake -S /workspace/implementation -B "$build/cpp" -DCMAKE_BUILD_TYPE=Release; then
  echo 'BLOCKED: Native CMake configuration failed. Check C++20 support and nlohmann_json >=3.12 CMake package in the existing image/prefix.' >&2
  exit 2
fi
cmake --build "$build/cpp" --parallel 8
python - "$build" <<'PY'
from pathlib import Path
import hashlib, json, struct, sys
root=Path(sys.argv[1])
paths=[root/'ocaml/default/compiler/compile.exe',root/'cpp/schema-runtime',root/'cpp/mask-server']
records=[]
for path in paths:
    raw=path.read_bytes()
    if raw[:4]!=b'\x7fELF' or struct.unpack('<H' if raw[5]==1 else '>H',raw[18:20])[0]!=183:
        raise SystemExit('BLOCKED: non-AArch64 executable: '+str(path))
    records.append(dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
print(json.dumps(dict(architecture='aarch64',binaries=records),indent=2),flush=True)
PY
CONTAINER
check_time
STAGE=native_cpu_smoke
printf 'STAGE %s\n' "$STAGE"
container bash -c 'cd /workspace && python -m unittest implementation.tests.test_regular_value_intersections.RegularValueIntersections.test_product_token_mask_has_budgeted_completions implementation.tests.test_conditional_property_counts.ConditionalPropertyCounts.test_conditional_counts_preserve_all_feasible_objects -v' 2>&1 | tee "$OUT_HOST/native-smoke.log"
check_time
STAGE=image_identity
sha256sum "$IMAGE" > "$OUT_HOST/image.sha256"
check_time
if [[ "$MODE" == pilot ]]; then
STAGE=synthetic_model_smoke
printf 'STAGE %s model=%s measured_cases=0\n' "$STAGE" "$MODEL"
container bash -c 'cd /workspace && exec python -m implementation.headroom_unlimited_vista "$@"' _ \
  --model "$MODEL" --tasks "$TASK" --smoke \
  --output "/scratch/headroom_results/$RUN_NAME/smoke" --session-deadline "$DEADLINE" 2>&1 | tee "$OUT_HOST/model-smoke.log"
check_time
fi
STAGE=measured_case
printf 'STAGE %s model=%s task=%s no_token_caps=true request_deadline=allocation_only retries=0\n' "$STAGE" "$MODEL" "$TASK"
container bash -c 'cd /workspace && exec python -m implementation.headroom_unlimited_vista "$@"' _ \
  --model "$MODEL" --tasks "$TASK" \
  --output "/scratch/headroom_results/$RUN_NAME" --session-deadline "$DEADLINE" 2>&1 | tee "$OUT_HOST/pilot.log"
STAGE=complete
printf 'STAGE complete raw_ready=%s; retain pilot attempt for subsequent rollout, never rerun it\n' "$OUT_HOST"
