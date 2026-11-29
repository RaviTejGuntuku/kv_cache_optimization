#!/usr/bin/env bash
# Execute only on an already approved, guarded RunPod session.
set -euo pipefail
PHASE="${PHASE:?smoke, pilot or full}"
[[ "$PHASE" == smoke || "$PHASE" == pilot || "$PHASE" == full ]] || exit 1
RUN_NAME="${RUN_NAME:?}"
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__structured_generation_headroom_(smoke|pilot|full)$ ]] || exit 1
SESSION_DEADLINE="${SESSION_DEADLINE:?Approved session deadline required}"
RUNPOD_POD_ID="${RUNPOD_POD_ID:?Approved pod identity required}"
WORKERS="${WORKERS:-1}"
WORKER_ONLY="${WORKER_ONLY:-0}"
[[ "$WORKER_ONLY" == 0 || "$WORKER_ONLY" == 1 ]] || exit 1
if [[ "$WORKER_ONLY" == 1 ]]; then
  WORKER_INDEX="${WORKER_INDEX:?Global shard index required in worker-only mode}"
  LOCAL_GPU="${LOCAL_GPU:-0}"
  [[ "$WORKER_INDEX" =~ ^[0-9]+$ && "$LOCAL_GPU" =~ ^[0-3]$ ]] || exit 1
fi
MODEL_IDS="${MODEL_IDS:-Qwen/Qwen3-8B}"
[[ "$WORKERS" =~ ^[1-4]$ ]] || exit 1
if [[ "$WORKER_ONLY" == 1 ]]; then
  (( WORKER_INDEX < WORKERS )) || exit 1
  export CUDA_VISIBLE_DEVICES="$LOCAL_GPU"
  EXPECTED_GPUS=1
else
  EXPECTED_GPUS="$WORKERS"
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false RUNPOD_POD_ID
export HF_HOME=/workspace/hf_home TRANSFORMERS_CACHE=/workspace/hf_home/hub
export HF_HUB_DISABLE_XET=1
cd "${RUNPOD_REMOTE_ROOT:-/root/kv_cache_research}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
ENV_ROOT="${STRUCTURED_GENERATION_ENV_ROOT:-/root/structured-generation-env}"
PYTHON="$ENV_ROOT/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  python -m venv --system-site-packages "$ENV_ROOT"
fi
REQ=experiments/specs/structured_generation_headroom/requirements-smoke.txt
REQ_HASH="$(sha256sum "$REQ" | cut -c 1-12)"
if [[ ! -f "$ENV_ROOT/.installed-$REQ_HASH" ]]; then
  "$PYTHON" -c 'import importlib.metadata as m; print("torch=="+m.version("torch"))' > "$ENV_ROOT/torch-constraint.txt"
  "$PYTHON" -m pip install -r "$REQ" -c "$ENV_ROOT/torch-constraint.txt"
  touch "$ENV_ROOT/.installed-$REQ_HASH"
fi
echo "STAGE runtime_contract phase=$PHASE pod=$RUNPOD_POD_ID workers=$WORKERS worker_only=$WORKER_ONLY models=$MODEL_IDS"
EXPECTED_GPUS="$EXPECTED_GPUS" "$PYTHON" - <<'PY'
import importlib.metadata as m
import json,os,torch
versions={p:m.version(p) for p in ['torch','transformers','xgrammar','llguidance','jsonschema']}
assert torch.cuda.is_available() and torch.cuda.device_count()>=int(os.environ['EXPECTED_GPUS'])
assert torch.cuda.is_bf16_supported() and torch.version.cuda=='12.8'
assert versions['torch'] in ['2.8.0+cu128','2.8.0.dev20250319+cu128']
for p,v in [('transformers','4.57.1'),('xgrammar','0.2.8'),('llguidance','1.9.1'),('jsonschema','4.25.1')]:
    assert versions[p]==v,(p,versions[p])
gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
assert all(any(kind in g for kind in ['A100','H100','H200']) for g in gpus)
print(json.dumps(dict(passed=True,versions=versions,gpus=gpus)),flush=True)
PY
if [[ "${SETUP_ONLY:-0}" == 1 ]]; then
  echo 'STAGE downloading_pinned_model_weights'
  "$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',
    allow_patterns=['*.json','*.safetensors','*.jinja','*.model','*.txt'])
PY
  echo 'STAGE setup_ready_no_generation_started'
  exit 0
fi
WORK_ROOT="/workspace/structured-generation-workers/$RUN_NAME"
OUT="/workspace/headroom_results/$RUN_NAME"
if [[ "$WORKER_ONLY" == 1 ]]; then
  FINAL_ROOT="$WORK_ROOT/worker-$WORKER_INDEX"
  test ! -e "$FINAL_ROOT"
  mkdir -p "$WORK_ROOT" /workspace/structured-generation-logs
else
  FINAL_ROOT="$OUT"
  test ! -e "$WORK_ROOT"
  test ! -e "$OUT"
  mkdir -p "$WORK_ROOT" /workspace/structured-generation-logs /workspace/headroom_results
fi
pids=()
finalize() {
  result=$?
  trap - EXIT
  if [[ "$result" != 0 ]]; then
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    if [[ "$WORKER_ONLY" != 1 ]]; then
      mkdir -p "$OUT/raw"
      cp -a "$WORK_ROOT" "$OUT/raw/failed-workers"
    fi
  fi
  mkdir -p "$FINAL_ROOT"
  "$PYTHON" benchmarking/setup/finalize_headroom_results.py "$FINAL_ROOT" || result=1
  exit "$result"
}
trap finalize EXIT
extra=()
[[ "$PHASE" != pilot ]] || extra+=(--pilot-warm)
RUN_PHASE="$PHASE"
if [[ "$PHASE" == smoke ]]; then
  RUN_PHASE=pilot
  extra+=(--integration-smoke --task-ids benchmark-stress-35)
fi
indices=()
if [[ "$WORKER_ONLY" == 1 ]]; then
  indices+=("$WORKER_INDEX")
else
  for ((i=0;i<WORKERS;i++)); do indices+=("$i"); done
fi
for i in "${indices[@]}"; do
  gpu="$i"
  [[ "$WORKER_ONLY" != 1 ]] || gpu="$LOCAL_GPU"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -m benchmarking.grammar_headroom.run_structured_generation \
    --platform runpod --session-deadline "$SESSION_DEADLINE" --phase "$RUN_PHASE" \
    --model-ids "$MODEL_IDS" --systems unconstrained,xgrammar,llguidance --workers "$WORKERS" --worker-index "$i" \
    --output "$WORK_ROOT/worker-$i" "${extra[@]}" \
    > "/workspace/structured-generation-logs/$RUN_NAME-worker-$i.out" \
    2> "/workspace/structured-generation-logs/$RUN_NAME-worker-$i.err" &
  pids+=("$!")
done
for ((i=0;i<${#pids[@]};i++)); do wait -n; done
if [[ "$WORKER_ONLY" == 1 ]]; then
  echo "STAGE worker_completed_raw_only worker=$WORKER_INDEX output=$FINAL_ROOT"
  exit 0
fi
workers=()
for ((i=0;i<WORKERS;i++)); do workers+=("$WORK_ROOT/worker-$i"); done
"$PYTHON" -m benchmarking.grammar_headroom.structured_generation_merge --output "$OUT" "${workers[@]}"
echo 'STAGE completed_raw_only_ready_for_mac_verification'
