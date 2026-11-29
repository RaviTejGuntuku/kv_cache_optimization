#!/bin/bash
set -euo pipefail
cd /root/kv_cache_research/numeric-v14-snapshot
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq libgmp-dev pkg-config
opam install --switch=default -y zarith.1.14
opam exec --switch=default -- dune build --root implementation
opam exec --switch=default -- dune runtest --root implementation
cmake -S implementation -B implementation/build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-linux -j4
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
export HF_HOME=/workspace/huggingface
python -m unittest discover -s implementation/tests -q
printf 'READY v14 regression gate passed\n'
python -u -m implementation.live_comparison --manifest docs/benchmark_contract_tasks/tasks.json --tasks T12 --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --vocabulary vocabulary-8b.json --max-tokens 2048 --output experiments/results/pilot_20261125_numeric/t12-8b-2048.json
python -u -m implementation.live_comparison --manifest docs/targeted_contract_stress/tasks.json --tasks S05 S10 --systems ours_local_masks --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --vocabulary vocabulary-8b.json --max-tokens 2048 --output experiments/results/pilot_20261125_numeric/presence-8b-2048.json
python -u -m implementation.live_comparison --manifest docs/targeted_contract_stress/tasks.json --tasks S05 S10 --systems ours_local_masks --evidence-gate --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --vocabulary vocabulary-8b.json --max-tokens 2048 --output experiments/results/pilot_20261125_numeric/evidence-8b-2048.json
printf 'DONE v14 experiments\n'
