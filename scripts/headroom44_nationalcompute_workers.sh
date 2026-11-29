#!/usr/bin/env bash
# Container entrypoint only. No provider APIs or machine lifecycle actions.
set -euo pipefail
cd /experiment/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
pids=()
cleanup() {
  result=$?
  trap - EXIT
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  exit "$result"
}
trap cleanup EXIT
for ((i=0;i<8;i++)); do
  cpus="$(python -c 'import os,sys;print(",".join(map(str,sorted(os.sched_getaffinity(0))[int(sys.argv[1])*8:(int(sys.argv[1])+1)*8])))' "$i")"
  env -u CUDA_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES="$i" \
    taskset -c "$cpus" python -m benchmarking.grammar_headroom.national_compute.run \
    --phase "$PHASE" --workers 8 --worker-index "$i" --session-deadline "$WORKLOAD_STOP_AT" \
    --lease-end "$LEASE_END_EPOCH" --output "/experiment/outputs/$RUN_ID/worker-$i" \
    > "/experiment/logs/$RUN_ID/worker-$i.out" 2> "/experiment/logs/$RUN_ID/worker-$i.err" &
  pids+=("$!")
done
for ((i=0;i<8;i++)); do
  wait "${pids[$i]}"
  python benchmarking/setup/finalize_headroom_results.py "/experiment/outputs/$RUN_ID/worker-$i"
done
echo 'STAGE complete_raw_workers_ready_for_mac_verification'
