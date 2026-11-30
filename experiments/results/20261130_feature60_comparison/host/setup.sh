#!/bin/bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive HF_HOME=/workspace/huggingface PYTHONUNBUFFERED=1
ROOT=/workspace/feature60
mkdir -p "$ROOT" /workspace/huggingface
while fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do sleep 5; done
apt-get update -qq
apt-get install -y -qq opam ocaml libgmp-dev pkg-config cmake ninja-build rsync nodejs > "$ROOT/apt.log" 2>&1
python -m pip install --no-compile 'transformers==4.57.1' 'xgrammar==0.2.8' 'llguidance==1.9.1' 'bitsandbytes==0.48.2' accelerate psutil jsonschema referencing sentencepiece protobuf > "$ROOT/pip.log" 2>&1
python "$ROOT/download.py" "$1" > "$ROOT/download.log" 2>&1 &
DOWNLOAD_PID=$!
opam init --disable-sandboxing -y --bare > "$ROOT/opam.log" 2>&1
opam switch create schema ocaml-system -y >> "$ROOT/opam.log" 2>&1
opam install --switch=schema -y dune yojson uutf zarith uri >> "$ROOT/opam.log" 2>&1
curl -fLsS https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o /tmp/json.tar.xz
mkdir -p /tmp/nlohmann
tar -xf /tmp/json.tar.xz -C /tmp/nlohmann --strip-components=1
cmake -S /tmp/nlohmann -B /tmp/nlohmann/build -DJSON_BuildTests=OFF -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --install /tmp/nlohmann/build
cd "$ROOT/source/implementation"
opam exec --switch=schema -- dune build
cmake -S . -B build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build build-linux -j4
python -m pip freeze > "$ROOT/packages.txt"
nvidia-smi -q > "$ROOT/hardware.txt"
wait "$DOWNLOAD_PID" || python "$ROOT/download.py" "$1" > "$ROOT/download-recovery.log" 2>&1
cd "$ROOT/source"
python -m implementation.feature60_experiment --output "$ROOT/dry-run" --model Qwen/Qwen3-8B --dry-run > "$ROOT/dry-run.json"
touch "$ROOT/SETUP_READY"
