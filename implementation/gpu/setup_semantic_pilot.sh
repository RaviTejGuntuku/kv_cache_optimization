#!/usr/bin/env bash
# Dependency/build setup only, on an already authorized Linux GPU pod.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
export HF_HOME=/workspace/huggingface
printf 'STAGE dependencies\n'
apt-get install -y ocaml opam build-essential pkg-config libgmp-dev curl nodejs cmake
python -m pip install 'transformers==4.57.1' 'xgrammar==0.2.8' 'jsonschema==4.25.1' accelerate requests psutil
printf 'STAGE model download and compiler toolchain\n'
python - <<'PY' &
from huggingface_hub import snapshot_download
from implementation.experiment1_gpu import MODEL,REVISION
snapshot_download(MODEL,revision=REVISION)
PY
model_download_pid=$!
if [[ ! -d /root/.opam/default ]]; then
  opam init --disable-sandboxing -y --bare
  opam switch create default ocaml-system -y
fi
opam install --switch=default dune yojson uutf zarith.1.14 uri.4.4.0 -y
opam exec --switch=default -- dune build --root implementation
curl -fsSL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz -o /tmp/schema-json.tar.xz
mkdir -p /tmp/schema-json-source
tar -xf /tmp/schema-json.tar.xz -C /tmp/schema-json-source --strip-components=1
cmake -S /tmp/schema-json-source -B /tmp/schema-json-build -DJSON_BuildTests=OFF
cmake --install /tmp/schema-json-build
cmake -S implementation -B implementation/build-linux -DCMAKE_BUILD_TYPE=Release
cmake --build implementation/build-linux -j 8
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
printf 'STAGE focused host checks\n'
python -m unittest implementation.tests.test_stream_generation implementation.tests.test_json_stream implementation.tests.test_optimization_pilot
python -m implementation.optimization_pilot --output /tmp/semantic-preflight --preflight-only
wait "$model_download_pid"
printf 'READY\n'
