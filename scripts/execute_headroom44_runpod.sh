#!/usr/bin/env bash
# Run only in an explicitly approved uniform-GPU session, guarded from the Mac.
set -euo pipefail
export RUNPOD_POD_ID="${RUNPOD_POD_ID:?}"
export SESSION_DEADLINE="${SESSION_DEADLINE:?}"
export HEADROOM44_GPUS="${HEADROOM44_GPUS:-2}"
export HEADROOM44_GPU_MATCH="${HEADROOM44_GPU_MATCH:-A100-SXM4-80GB}"
[[ "$HEADROOM44_GPUS" == 2 || "$HEADROOM44_GPUS" == 4 ]] || exit 2
export PHASE="${PHASE:?setup, pilot or full}"
[[ "$PHASE" == setup || "$PHASE" == pilot || "$PHASE" == full ]] || exit 2
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME=/workspace/hf_home HF_HUB_CACHE=/workspace/hf_home/hub TRANSFORMERS_CACHE=/workspace/hf_home/hub HF_HUB_DISABLE_XET=1
cd "${RUNPOD_REMOTE_ROOT:-/root/kv_cache_research}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
ENV_ROOT=/root/headroom44-env
PYTHON="$ENV_ROOT/bin/python"
if [[ ! -x "$PYTHON" ]]; then python -m venv --system-site-packages "$ENV_ROOT"; fi
REQ=experiments/specs/structured_generation_headroom/requirements-smoke.txt
REQ_HASH="$(sha256sum "$REQ" | cut -c 1-12)"
if [[ ! -f "$ENV_ROOT/.installed-$REQ_HASH" ]]; then
  "$PYTHON" -c 'import importlib.metadata as m;print("torch=="+m.version("torch"))' > "$ENV_ROOT/torch-constraint.txt"
  "$PYTHON" -m pip install -r "$REQ" -c "$ENV_ROOT/torch-constraint.txt"
  touch "$ENV_ROOT/.installed-$REQ_HASH"
fi
echo "STAGE runtime_contract phase=$PHASE pod=$RUNPOD_POD_ID"
"$PYTHON" - <<'PY'
import importlib.metadata as m
import json,os,torch
versions={p:m.version(p) for p in ['torch','transformers','xgrammar','llguidance','jsonschema']}
assert torch.cuda.is_available() and torch.cuda.device_count()==int(os.environ['HEADROOM44_GPUS'])
assert torch.cuda.is_bf16_supported() and torch.version.cuda=='12.8'
assert versions['torch'] in ['2.8.0+cu128','2.8.0.dev20250319+cu128']
for p,v in [('transformers','4.57.1'),('xgrammar','0.2.8'),('llguidance','1.9.1'),('jsonschema','4.25.1')]:
    assert versions[p]==v,(p,versions[p])
gpus=[torch.cuda.get_device_name(i) for i in range(int(os.environ['HEADROOM44_GPUS']))]
assert all(os.environ['HEADROOM44_GPU_MATCH'] in g for g in gpus)
assert all(torch.cuda.get_device_properties(i).total_memory>=79_000_000_000 for i in range(int(os.environ['HEADROOM44_GPUS'])))
assert len(os.sched_getaffinity(0))>=8*int(os.environ['HEADROOM44_GPUS'])
q=torch.randn(1,2,4,8,device='cuda',dtype=torch.bfloat16)
assert torch.isfinite(torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)).all()
print(json.dumps(dict(passed=True,gpus=gpus,versions=versions)),flush=True)
PY
if [[ "$PHASE" == setup ]]; then
  echo 'STAGE download_four_pinned_models'
  "$PYTHON" -m benchmarking.grammar_headroom.headroom44_model_files
  echo 'STAGE setup_ready_no_generation'
  exit 0
fi
RUN_NAME="${RUN_NAME:?}"
[[ "$RUN_NAME" =~ ^[0-9]{8}T[0-9]{6}Z__structured_generation_headroom_(pilot|full)$ ]] || exit 2
WORK_ROOT="/workspace/headroom44-workers/$RUN_NAME"
OUT="/workspace/headroom_results/$RUN_NAME"
test ! -e "$WORK_ROOT"
test ! -e "$OUT"
mkdir -p "$WORK_ROOT" /workspace/structured-generation-logs /workspace/headroom_results
pids=()
cleanup() {
  result=$?
  trap - EXIT
  if [[ "$result" != 0 ]]; then
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    echo "STAGE failed_raw_workers_preserved status=$result"
  fi
  exit "$result"
}
trap cleanup EXIT
for ((i=0;i<HEADROOM44_GPUS;i++)); do
  cpus="$("$PYTHON" -c 'import os,sys;print(",".join(map(str,sorted(os.sched_getaffinity(0))[int(sys.argv[1])*8:(int(sys.argv[1])+1)*8])))' "$i")"
  CUDA_VISIBLE_DEVICES="$i" taskset -c "$cpus" "$PYTHON" -m benchmarking.grammar_headroom.run_headroom44 \
    --platform runpod --runpod-gpu-match "$HEADROOM44_GPU_MATCH" --phase "$PHASE" --workers "$HEADROOM44_GPUS" --worker-index "$i" \
    --session-deadline "$SESSION_DEADLINE" --output "$WORK_ROOT/worker-$i" \
    > "/workspace/structured-generation-logs/$RUN_NAME-worker-$i.out" \
    2> "/workspace/structured-generation-logs/$RUN_NAME-worker-$i.err" &
  pids+=("$!")
done
for ((i=0;i<HEADROOM44_GPUS;i++)); do
  wait "${pids[$i]}"
  "$PYTHON" benchmarking/setup/finalize_headroom_results.py "$WORK_ROOT/worker-$i"
done
workers=()
for ((i=0;i<HEADROOM44_GPUS;i++)); do workers+=("$WORK_ROOT/worker-$i"); done
"$PYTHON" -m benchmarking.grammar_headroom.structured_generation_merge --output "$OUT" "${workers[@]}"
"$PYTHON" benchmarking/setup/finalize_headroom_results.py "$OUT"
echo 'STAGE complete_raw_ready_for_mac_verification'
