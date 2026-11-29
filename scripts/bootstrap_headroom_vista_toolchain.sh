#!/usr/bin/env bash
# Scratch-only ARM64 build prerequisites. Never submits jobs or changes the SIF.
set -euo pipefail
block() { printf 'BLOCKED: %s\n' "$*" >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || block 'Bootstrap must run inside an authorized Vista allocation, not on a login node.'
[[ "$(uname -m)" == aarch64 ]] || block 'Expected an ARM64 Vista compute node.'
[[ -n "${SCRATCH:-}" ]] || block 'SCRATCH is not set.'
REPO_ROOT="$SCRATCH/kv_cache_research"
IMAGE="$SCRATCH/containers/kv-cache-research_vista-cu128.sif"
PREFIX="$SCRATCH/headroom-toolchain"
[[ -f "$IMAGE" ]] || block "Existing image missing: $IMAGE"
for tool in curl sha256sum flock; do command -v "$tool" >/dev/null || block "Host prerequisite missing: $tool"; done
mkdir -p "$PREFIX/bin" "$PREFIX/downloads" "$PREFIX/logs"
exec 9>"$PREFIX/bootstrap.lock"
flock -n 9 || block 'Another process is building the scratch toolchain.'
if [[ -f "$PREFIX/READY" ]]; then
  printf 'STAGE bootstrap_already_ready prefix=%s (pilot revalidates tools and native build)\n' "$PREFIX"
  exit 0
fi
REQ_HASH="$(sha256sum "$REPO_ROOT/experiments/specs/structured_generation_headroom/requirements-smoke.txt" | cut -c 1-12)"
PYTHON_PATH=/workspace
[[ ! -d "$SCRATCH/structured-generation-deps-$REQ_HASH" ]] || PYTHON_PATH="/scratch/structured-generation-deps-$REQ_HASH:/workspace"
set +u
module load tacc-apptainer
set -u
container() {
  apptainer exec --bind "$SCRATCH:/scratch" --bind "$REPO_ROOT:/workspace" \
    --env "PYTHONPATH=$PYTHON_PATH" --env PYTHONUNBUFFERED=1 \
    --env CC=/usr/bin/gcc --env CXX=/usr/bin/g++ --env AR=/usr/bin/ar --env RANLIB=/usr/bin/ranlib \
    --env CFLAGS= --env CXXFLAGS= --env CPPFLAGS= --env LDFLAGS= \
    --env C_INCLUDE_PATH=/scratch/headroom-toolchain/include --env LIBRARY_PATH=/scratch/headroom-toolchain/lib \
    --env PKG_CONFIG_PATH=/scratch/headroom-toolchain/lib/pkgconfig \
    --env OPAMROOT=/scratch/headroom-toolchain/opam \
    --env OPAMJOBS=8 --env OPAMYES=1 --env OPAMDEPEXT=false \
    "$IMAGE" "$@"
}
# The validator needs a real ECMAScript implementation, installed in scratch only.
node_archive="$PREFIX/downloads/node-v22.13.1-linux-arm64.tar.xz"
node_sha=0a237c413ccbab920640438bf6e1a32edb19845bdc21f0e1cd5b91545ce1c126
printf 'STAGE scratch_node_install version=22.13.1\n'
if [[ ! -f "$node_archive" ]]; then
  curl --fail --location --proto '=https' --tlsv1.2 \
    https://nodejs.org/dist/v22.13.1/node-v22.13.1-linux-arm64.tar.xz -o "$node_archive.part"
  printf '%s  %s\n' "$node_sha" "$node_archive.part" | sha256sum -c -
  mv "$node_archive.part" "$node_archive"
fi
printf '%s  %s\n' "$node_sha" "$node_archive" | sha256sum -c -
mkdir -p "$PREFIX/node"
tar -xJf "$node_archive" --strip-components=1 -C "$PREFIX/node"
ln -sfn ../node/bin/node "$PREFIX/bin/node"
export APPTAINERENV_PREPEND_PATH=/scratch/headroom-toolchain/bin
gmp_archive="$PREFIX/downloads/gmp-6.3.0.tar.xz"
gmp_sha=a3c2b80201b89e68616f4ad30bc66aee4927c3ce50e33929ca819d5c43538898
if [[ ! -f "$gmp_archive" ]]; then
  curl --fail --location --proto '=https' --tlsv1.2 https://ftp.gnu.org/gnu/gmp/gmp-6.3.0.tar.xz -o "$gmp_archive.part"
  printf '%s  %s\n' "$gmp_sha" "$gmp_archive.part" | sha256sum -c -
  mv "$gmp_archive.part" "$gmp_archive"
fi
printf '%s  %s\n' "$gmp_sha" "$gmp_archive" | sha256sum -c -
printf 'STAGE bootstrap_inventory job=%s prefix=%s image_unchanged=true\n' "$SLURM_JOB_ID" "$PREFIX"
container bash -s <<'CONTAINER' 2>&1 | tee "$PREFIX/logs/inventory-$SLURM_JOB_ID.log"
set -euo pipefail
for tool in python gcc g++ make cmake pkg-config git tar xz patch unzip node; do
  command -v "$tool" || { echo "BLOCKED: Existing image lacks $tool; provide an approved scratch prefix/image dependency, no apt/root modification attempted." >&2; exit 2; }
done
gcc --version | head -n 1
cmake --version | head -n 1
pkg-config --version
node --version
node -e 'if (!new RegExp("^a+$", "u").test("aa")) process.exit(1); console.log("ECMAScript regex interpreter available")'
mkdir -p /scratch/headroom-toolchain/probes
printf '#include <span>\nint main(){int x=0;std::span<int> s(&x,1);return s[0];}\n' | \
  g++ -std=c++20 -x c++ - -o /scratch/headroom-toolchain/probes/cxx20-check
python - <<'PY'
import importlib.metadata as metadata
import json
expected={'torch':'2.9.0+cu128','transformers':'4.57.1','llguidance':'1.9.1','xgrammar':'0.2.8','jsonschema':'4.25.1'}
actual={name:metadata.version(name) for name in expected}
print(json.dumps({'expected':expected,'actual':actual},indent=2),flush=True)
if actual != expected:
    raise SystemExit('BLOCKED: Python runtime versions differ; repair existing ARM64 dependency overlay before spending time on native builds.')
import torch, transformers, llguidance, xgrammar, jsonschema
from implementation.schema_validation import validator_for
assert validator_for({'type':'string','pattern':'^a+$'}).is_valid('aa')
print('Python imports and independent regex validation passed; no GPU/model execution',flush=True)
PY
if [[ ! -f /scratch/headroom-toolchain/include/gmp.h ]]; then
  printf 'STAGE scratch_gmp_build version=6.3.0 jobs=8\n'
  mkdir -p /scratch/headroom-toolchain/src/gmp-6.3.0
  tar -xJf /scratch/headroom-toolchain/downloads/gmp-6.3.0.tar.xz --strip-components=1 -C /scratch/headroom-toolchain/src/gmp-6.3.0
  (
    cd /scratch/headroom-toolchain/src/gmp-6.3.0
    ./configure --prefix=/scratch/headroom-toolchain --disable-shared --with-pic
    make -j8
    make install
  )
fi
printf '#include <gmp.h>\nint main(void){mpz_t n;mpz_init(n);mpz_clear(n);return 0;}\n' | \
  gcc -x c - -lgmp -o /scratch/headroom-toolchain/probes/gmp-check || { echo 'BLOCKED: GMP headers/link library unavailable; supply ARM64 GMP development files.' >&2; exit 2; }
/scratch/headroom-toolchain/probes/gmp-check
CONTAINER
fetch() {
  local url=$1 path=$2 expected=$3
  if [[ ! -f "$path" ]]; then
    curl --fail --location --proto '=https' --tlsv1.2 "$url" -o "$path.part"
    printf '%s  %s\n' "$expected" "$path.part" | sha256sum -c -
    mv "$path.part" "$path"
  fi
  printf '%s  %s\n' "$expected" "$path" | sha256sum -c -
}
printf 'STAGE pinned_downloads\n'
# Official release binary; SHA512 independently agrees with ocaml/opam shell/install.sh.
fetch https://github.com/ocaml/opam/releases/download/2.3.0/opam-2.3.0-arm64-linux \
  "$PREFIX/downloads/opam-2.3.0-arm64-linux" c363d070b1771b6830c6806eb9fd5ff1a54d0fe97bf389cd2dff20b6d203b2ad
# Official v3.12.0 release notes publish this archive SHA256.
fetch https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz \
  "$PREFIX/downloads/json-3.12.0.tar.xz" 42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
cp "$PREFIX/downloads/opam-2.3.0-arm64-linux" "$PREFIX/bin/opam"
chmod 755 "$PREFIX/bin/opam"
sha256sum "$PREFIX/downloads/opam-2.3.0-arm64-linux" "$PREFIX/downloads/json-3.12.0.tar.xz" > "$PREFIX/logs/downloads-$SLURM_JOB_ID.sha256"
printf 'STAGE scratch_native_install compiler=4.14.2 jobs=8 opam_root=%s\n' "$PREFIX/opam"
container bash -s <<'CONTAINER' 2>&1 | tee "$PREFIX/logs/build-$SLURM_JOB_ID.log"
set -euo pipefail
export PATH="/scratch/headroom-toolchain/bin:$PATH"
prefix=/scratch/headroom-toolchain
[[ "$(opam --version)" == 2.3.0 ]] || { echo 'BLOCKED: Incorrect downloaded opam version' >&2; exit 2; }
if [[ ! -f "$OPAMROOT/config" ]]; then
  opam init --bare --no-setup --disable-sandboxing --yes default https://opam.ocaml.org
fi
if ! opam switch list --short | grep -Fxq 4.14.2; then
  opam switch create 4.14.2 ocaml-base-compiler.4.14.2 --jobs=8 --yes
else
  opam install --switch=4.14.2 ocaml-base-compiler.4.14.2 --jobs=8 --yes
fi
# GMP is already built and link-tested in the scratch prefix, not installed by apt.
opam install --switch=4.14.2 --jobs=8 --yes --no-depexts dune ocamlfind yojson uutf zarith.1.14 uri.4.4.0
opam exec --switch=4.14.2 -- ocamlc -version
opam exec --switch=4.14.2 -- ocamlfind query yojson uutf zarith uri
opam list --switch=4.14.2 --installed --columns=name,version > "$prefix/installed-opam-packages.txt"
mkdir -p "$prefix/src/json-3.12.0"
tar -xJf "$prefix/downloads/json-3.12.0.tar.xz" --strip-components=1 -C "$prefix/src/json-3.12.0"
cmake -S "$prefix/src/json-3.12.0" -B "$prefix/build-json" \
  -DJSON_BuildTests=OFF -DJSON_Install=ON -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --install "$prefix/build-json"
mkdir -p "$prefix/probes/cmake"
cat > "$prefix/probes/cmake/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.20)
project(headroom_toolchain_check LANGUAGES CXX)
find_package(nlohmann_json 3.12.0 EXACT REQUIRED)
CMAKE
cmake -S "$prefix/probes/cmake" -B "$prefix/probes/cmake-build" -DCMAKE_PREFIX_PATH="$prefix"
python - <<'PY'
import json, platform, subprocess
from pathlib import Path
prefix=Path('/scratch/headroom-toolchain')
metadata=dict(architecture=platform.machine(),opam=subprocess.check_output(['opam','--version'],text=True).strip(),
             ocaml=subprocess.check_output(['opam','exec','--switch=4.14.2','--','ocamlc','-version'],text=True).strip(),
             nlohmann_json='3.12.0',image_modified=False,scope='Scratch prefix only; no system packages installed')
assert metadata['architecture']=='aarch64' and metadata['ocaml']=='4.14.2'
(prefix/'toolchain.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(metadata,indent=2),flush=True)
PY
CONTAINER
printf 'opam=2.3.0 ocaml=4.14.2 nlohmann_json=3.12.0 job=%s\n' "$SLURM_JOB_ID" > "$PREFIX/READY.pending"
mv "$PREFIX/READY.pending" "$PREFIX/READY"
printf 'STAGE bootstrap_ready prefix=%s; existing SIF untouched; launch pilot separately in this allocation if time remains\n' "$PREFIX"
