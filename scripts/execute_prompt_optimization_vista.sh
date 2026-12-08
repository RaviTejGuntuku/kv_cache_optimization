#!/usr/bin/env bash
# Execute an authorized pilot inside Vista; never submit jobs or rebuild images.
set -euo pipefail
block() { printf 'BLOCKED: %s\n' "$*" >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || block 'Requires an authorized Vista allocation.'
[[ "${SLURM_NNODES:-1}" == 1 ]] || block 'Pilot requires exactly one node.'
[[ "$(uname -m)" == aarch64 ]] || block 'Expected Vista ARM64; never run Mac native artifacts.'
[[ -n "${SCRATCH:-}" ]] || block 'SCRATCH is required.'
RUN_NAME="${RUN_NAME:?Set a new timestamped run name}"
EXPERIMENT_MODE="${EXPERIMENT_MODE:-optimize}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
WEIGHT_PRECISION="${WEIGHT_PRECISION:-bf16}"
[[ "$EXPERIMENT_MODE" == optimize || "$EXPERIMENT_MODE" == reproducibility || "$EXPERIMENT_MODE" == comparison || "$EXPERIMENT_MODE" == local_prompts || "$EXPERIMENT_MODE" == local_screen || "$EXPERIMENT_MODE" == local_revision ]] || block 'Unknown experiment mode.'
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__prompt_(optimization|reproducibility|comparison)_tacc_(pilot|full)$ ]] || block 'Invalid run name.'
SOURCE_REVISION="${SOURCE_REVISION:?Set the source Git commit}"
[[ "$SOURCE_REVISION" =~ ^[0-9a-f]{40}$ ]] || block 'SOURCE_REVISION must be an immutable Git40.'
REPO_ROOT="$SCRATCH/kv_cache_research"
IMAGE="$SCRATCH/containers/kv-cache-research_vista-cu128.sif"
IMAGE_SHA=c923c4d510b04a4426f4f59b39862cbf2e10e9858c135547d3ba653c3d62f444
OUT_HOST="$SCRATCH/headroom_results/$RUN_NAME"
BUILD_HOST="$SCRATCH/headroom-builds/$RUN_NAME"
REQ=experiments/specs/prompt_optimization_tacc/requirements-optimizer.txt
SPLIT=experiments/specs/prompt_optimization_tacc/split.json
TASKS=experiments/specs/targeted_semantic60/tasks.json
for path in "$IMAGE" "$REPO_ROOT/$REQ" "$REPO_ROOT/$SPLIT" "$REPO_ROOT/$TASKS" \
  "$REPO_ROOT/implementation/prompt_optimization_tacc.py" "$SCRATCH/headroom-toolchain/READY"; do
  [[ -f "$path" ]] || block "Required existing file missing: $path (no image/toolchain bootstrap attempted)."
done
[[ ! -e "$OUT_HOST" && ! -e "$BUILD_HOST" ]] || block 'Run/build directory exists; never reuse a measured run.'
if [[ -d "$REPO_ROOT/.git" ]]; then
  [[ "$(git -C "$REPO_ROOT" rev-parse HEAD)" == "$SOURCE_REVISION" ]] || block 'Source revision differs from remote Git HEAD.'
fi
END_TEXT="$(squeue -h -j "$SLURM_JOB_ID" -o %e | head -n 1)"
END_EPOCH="$(date -d "$END_TEXT" +%s)" || block 'Cannot determine allocation end.'
DEADLINE=$((END_EPOCH-120))
[[ "$DEADLINE" -gt "$(date +%s)" ]] || block 'No allocation time remains after save reserve.'
REQ_HASH="$(sha256sum "$REPO_ROOT/$REQ" | cut -c 1-12)"
BASE_HASH="$(sha256sum "$REPO_ROOT/experiments/specs/structured_generation_headroom/requirements-smoke.txt" | cut -c 1-12)"
DEP_HOST="$SCRATCH/prompt-optimizer-deps-$REQ_HASH"
BASE_HOST="$SCRATCH/structured-generation-deps-$BASE_HASH"
[[ -d "$BASE_HOST" ]] || block "Pinned baseline overlay missing: $BASE_HOST"
mkdir -p "$OUT_HOST" "$BUILD_HOST"
set +u
module load tacc-apptainer
set -u
export APPTAINERENV_PREPEND_PATH=/scratch/headroom-toolchain/bin:/scratch/headroom-toolchain/opam/4.14.2/bin
container() {
  apptainer exec --nv --bind "$REPO_ROOT:/workspace" --bind "$SCRATCH:/scratch" \
    --env "PYTHONPATH=/scratch/prompt-optimizer-deps-$REQ_HASH:/scratch/structured-generation-deps-$BASE_HASH:/workspace" \
    --env PYTHONUNBUFFERED=1 --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=8 \
    --env PYTHONHASHSEED=0 --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    --env HF_HOME=/scratch/hf_home --env TRANSFORMERS_CACHE=/scratch/hf_home/transformers \
    --env OPAMROOT=/scratch/headroom-toolchain/opam --env OPAMSWITCH=4.14.2 \
    --env CMAKE_PREFIX_PATH=/scratch/headroom-toolchain --env C_INCLUDE_PATH=/scratch/headroom-toolchain/include \
    --env LIBRARY_PATH=/scratch/headroom-toolchain/lib --env PKG_CONFIG_PATH=/scratch/headroom-toolchain/lib/pkgconfig \
    --env CC=/usr/bin/gcc --env CXX=/usr/bin/g++ --env AR=/usr/bin/ar --env RANLIB=/usr/bin/ranlib \
    --env CFLAGS= --env CXXFLAGS= --env CPPFLAGS= --env LDFLAGS= \
    --env "SCHEMA_COMPILER=/scratch/headroom-builds/$RUN_NAME/ocaml/default/compiler/compile.exe" \
    --env "SCHEMA_RUNTIME=/scratch/headroom-builds/$RUN_NAME/cpp/schema-runtime" \
    "$IMAGE" "$@"
}
STAGE=image_identity
IMAGE_VERIFIED=0
finish() {
  status=$?
  trap - EXIT
  printf '{"stage":"%s","exit_code":%s,"slurm_job_id":"%s","session_deadline":%s}\n' \
    "$STAGE" "$status" "$SLURM_JOB_ID" "$DEADLINE" > "$OUT_HOST/launcher-exit.json"
  if [[ "$IMAGE_VERIFIED" == 1 ]]; then
    container python /workspace/benchmarking/setup/finalize_headroom_results.py "/scratch/headroom_results/$RUN_NAME" || status=2
  fi
  printf 'STAGE exit stage=%s status=%s raw=%s; sync and verify on Mac before analysis\n' "$STAGE" "$status" "$OUT_HOST"
  exit "$status"
}
trap finish EXIT
check_time() { [[ "$(date +%s)" -lt "$DEADLINE" ]] || block 'Allocation save reserve reached; no new stage starts.'; }
printf 'STAGE allocation job=%s node=%s deadline=%s reserve_seconds=120\n' "$SLURM_JOB_ID" "$(hostname)" "$DEADLINE"
printf '%s  %s\n' "$IMAGE_SHA" "$IMAGE" | sha256sum -c -
IMAGE_VERIFIED=1
printf '%s  %s\n' "$IMAGE_SHA" "$IMAGE" > "$OUT_HOST/image.sha256"
STAGE=source_inventory
container python - "$SOURCE_REVISION" "/scratch/headroom_results/$RUN_NAME" <<'PY'
import hashlib, json, pathlib, sys
root=pathlib.Path('/workspace');out=pathlib.Path(sys.argv[2])
files=[]
for folder in ('implementation','benchmarking','experiments/specs/prompt_optimization_tacc'):
    for path in sorted((root/folder).rglob('*')):
        if path.is_file() and path.suffix in {'.py','.ml','.mli','.cpp','.hpp','.h','.txt','.json','.md'} and not {'__pycache__','_build','build','build-asan'}.intersection(path.relative_to(root).parts):
            files.append(dict(path=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
for name in ('experiments/specs/targeted_semantic60/tasks.json','scripts/execute_prompt_optimization_vista.sh'):
    path=root/name;files.append(dict(path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
(out/'source_inventory.json').write_text(json.dumps(dict(source_revision=sys.argv[1],files=files),indent=2)+'\n')
print('Source inventory recorded:',len(files),'files',flush=True)
PY
check_time
STAGE=optimizer_dependencies
printf 'STAGE %s isolated_overlay=%s\n' "$STAGE" "$DEP_HOST"
# Require a fully pinned lock; no resolver can replace torch/CUDA or base packages.
if [[ ! -f "$DEP_HOST/READY" ]]; then
  [[ ! -e "$DEP_HOST" ]] || block 'Incomplete optimizer overlay exists; inspect it, do not overwrite.'
  mkdir "$DEP_HOST"
  container python - "$REQ" <<'PY'
import pathlib,re,sys
lines=pathlib.Path('/workspace',sys.argv[1]).read_text().splitlines()
packages=[line.strip() for line in lines if line.strip() and not line.lstrip().startswith('#')]
if not packages or any(not re.fullmatch(r'[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+',p) for p in packages):
    raise SystemExit('BLOCKED: optimizer requirements must contain exact package==version pins only')
if 'gepa==0.1.4' not in packages:raise SystemExit('BLOCKED: gepa==0.1.4 required')
PY
  container python -m pip install --no-deps --target "/scratch/prompt-optimizer-deps-$REQ_HASH" -r "/workspace/$REQ" 2>&1 | tee "$OUT_HOST/optimizer-install.log"
  container python -c 'import gepa; import importlib.metadata as m; assert m.version("gepa")=="0.1.4"; print("GEPA import and pin verified",flush=True)'
  cp "$REPO_ROOT/$REQ" "$DEP_HOST/requirements.txt"
  touch "$DEP_HOST/READY"
fi
check_time
STAGE=runtime_contract
container bash -c 'cd /workspace && python -m benchmarking.setup.check_schema_stress_runtime --platform vista' 2>&1 | tee "$OUT_HOST/runtime-contract.log"
container python -c 'import gepa,xgrammar; import importlib.metadata as m; assert m.version("gepa")=="0.1.4"; assert m.version("xgrammar")=="0.2.8"; print("Optimizer/baseline pins verified",flush=True)' 2>&1 | tee "$OUT_HOST/optimizer-contract.log"
check_time
STAGE=native_build
printf 'STAGE %s build=%s\n' "$STAGE" "$BUILD_HOST"
container bash -s -- "/scratch/headroom-builds/$RUN_NAME" <<'BUILD' 2>&1 | tee "$OUT_HOST/native-build.log"
set -euo pipefail
build=$1
cd /workspace
opam exec -- ocamlfind query yojson uutf zarith uri
node --version
opam exec -- dune build --root /workspace/implementation --build-dir "$build/ocaml" compiler/compile.exe
cmake -S /workspace/implementation -B "$build/cpp" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build/cpp" --parallel 8
python - "$build" <<'PY'
import hashlib,json,pathlib,struct,sys
root=pathlib.Path(sys.argv[1]);records=[]
for path in (root/'ocaml/default/compiler/compile.exe',root/'cpp/schema-runtime',root/'cpp/mask-server'):
    data=path.read_bytes()
    if data[:4]!=b'\x7fELF' or struct.unpack('<H' if data[5]==1 else '>H',data[18:20])[0]!=183:raise SystemExit('Not AArch64: '+str(path))
    records.append(dict(path=str(path),sha256=hashlib.sha256(data).hexdigest()))
print(json.dumps(records,indent=2),flush=True)
PY
BUILD
check_time
STAGE=native_smoke
container bash -c 'cd /workspace && python -m unittest implementation.tests.test_forced_tokens -v' 2>&1 | tee "$OUT_HOST/forced-span-helper-tests.log"
check_time
STAGE=pilot_optimization
extra=(--stage optimize)
if [[ "$EXPERIMENT_MODE" == reproducibility ]]; then
  STAGE=pilot_reproducibility
  extra=(--stage evaluate --strict-determinism --repetitions 3 --ids M-eval-179 M-eval-052 M-eval-364)
fi
if [[ "$EXPERIMENT_MODE" == comparison ]]; then
  STAGE=original60_comparison
  extra=(--stage compare --strict-determinism --repetitions 1)
fi
if [[ "$EXPERIMENT_MODE" == local_prompts ]]; then
  STAGE=original60_local_prompts
  extra=(--stage compare --strict-determinism --repetitions 1 --systems ours
    --template experiments/specs/prompt_optimization_tacc/deterministic_local_v1.json)
fi
if [[ "$EXPERIMENT_MODE" == local_screen || "$EXPERIMENT_MODE" == local_revision ]]; then
  STAGE=local_prompt_screen
  extra=(--stage local-screen --strict-determinism --repetitions 1 --systems ours)
fi
if [[ "$EXPERIMENT_MODE" == local_revision ]]; then
  STAGE=local_prompt_revision
  extra=(--stage local-revision --strict-determinism --repetitions 1 --systems ours
    --template experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json)
fi
printf 'STAGE %s model=%s precision=%s schema_context=omit budget=12 reasoning=off retries=0\n' "$STAGE" "$MODEL_ID" "$WEIGHT_PRECISION"
REMAINING=$((DEADLINE-$(date +%s)))
[[ "$REMAINING" -gt 0 ]] || block 'No optimization time remains.'
# The runner obeys its epoch deadline; timeout is only an administrative backup.
container timeout --signal=TERM --kill-after=30 "$REMAINING" bash -c \
  'cd /workspace && exec python -m implementation.prompt_optimization_tacc "$@"' _ \
  --output "/scratch/headroom_results/$RUN_NAME/raw" "${extra[@]}" --schema-context omit \
  --model "$MODEL_ID" --weight-precision "$WEIGHT_PRECISION" --budget 12 \
  --split "$SPLIT" --tasks "$TASKS" --source-revision "$SOURCE_REVISION" \
  --session-deadline "$DEADLINE" --generation-seconds 300 2>&1 | tee "$OUT_HOST/pilot.log"
STAGE=complete
printf 'STAGE complete raw_ready=%s; verify inventory AND measurement gates locally\n' "$OUT_HOST"
