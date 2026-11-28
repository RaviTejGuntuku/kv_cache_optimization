#!/usr/bin/env bash
# Run only in the specifically authorized four-GPU RunPod session.
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
out=/workspace/headroom-replay
mode=${1:?Expected pilot or full}
deadline=${2:?Expected approved session deadline epoch}
selection=()
case "$mode" in
 pilot) selection=(--tasks benchmark-stress-35 benchmark-control-01) ;;
 full) ;;
 *) echo 'Expected pilot or full' >&2; exit 2 ;;
esac
mkdir -p "$out/logs"
models=('Qwen/Qwen3-8B' 'Qwen/Qwen3-14B' 'mistralai/Mistral-7B-Instruct-v0.3' 'mistralai/Mistral-Small-24B-Instruct-2501')
for gpu in 0 1 2 3; do
 test ! -e "$out/logs/$mode-$gpu.log" || { echo "Refusing to overwrite $mode-$gpu.log" >&2; exit 2; }
done
pids=()
for gpu in 0 1 2 3; do
 CUDA_VISIBLE_DEVICES=$gpu python -u -m implementation.headroom_replay \
  --model "${models[$gpu]}" --output "$out" --session-deadline "$deadline" \
  "${selection[@]}" > "$out/logs/$mode-$gpu.log" 2>&1 &
 pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
