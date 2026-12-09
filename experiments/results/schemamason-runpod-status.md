# SchemaMason RunPod status

Updated: 2026-12-09T00:58:32.770220+00:00

Four separate Secure Cloud L40S pods, one pinned model per pod. Approved cap: three hours per pod and $15.60 compute plus storage. Live confirmed price: $1.09/GPU-hour. All guards remain enabled; independent launchd profiles run every 20 seconds with 10740-second stop deadlines. Worker generation deadlines are 180 seconds earlier.

| Model | Pod ID | Status | Scheduled cells | Smoke | Synced local results | Confirmed stop |
|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B | asrr952rbfo6dm | RUNNING | 0/240 results; 0 reserved | pending | Pending | No |
| Qwen/Qwen3-14B | q9uo98ox5mkz9x | RUNNING | 0/240 results; 0 reserved | pending | Pending | No |
| mistralai/Mistral-7B-Instruct-v0.3 | g3fu5nvpr60tf8 | RUNNING | 0/240 results; 0 reserved | pending | Pending | No |
| mistralai/Mistral-Nemo-Instruct-2407 | xl4s9y49nma7n8 | RUNNING | 0/240 results; 0 reserved | pending | Pending | No |

## Current progress and blockers

- **Qwen/Qwen3-8B**: {"completed": 0, "reserved": 0, "setup-launch.log": ["STAGE 2026-12-09T00:57:57Z setup-complete", "Compiler: /workspace/schemamason/source/implementation/_build/default/compiler/compile.exe", "Runtime: /workspace/schemamason/source/implementation/build-linux/schema-runtime", "Next: SchemaMason synthetic smoke and telemetry gate before scheduled cells."]}
- **Qwen/Qwen3-14B**: {"completed": 0, "reserved": 0, "worker.log": ["Unpacking ocaml-interp (4.13.1-3ubuntu1) ...", "Selecting previously unselected package ocaml.", "Preparing to unpack .../35-ocaml_4.13.1-3ubuntu1_amd64.deb ...", "Unpacking ocaml (4.13.1-3ubuntu1) ..."]}
- **mistralai/Mistral-7B-Instruct-v0.3**: {"completed": 0, "reserved": 0, "worker.log": ["  Attempting uninstall: typing-extensions", "    Found existing installation: typing_extensions 4.12.2", "    Uninstalling typing_extensions-4.12.2:", "      Successfully uninstalled typing_extensions-4.12.2"]}
- **mistralai/Mistral-Nemo-Instruct-2407**: {"completed": 0, "reserved": 0, "worker.log": ["∗ installed ocaml-config.2", "∗ installed ocaml.4.13.1", "Done.", "# Run eval $(opam env --switch=default) to update the current shell environment"]}

## Verified preflight

- Existing inventory had seven older pods, all EXITED; no duplicate SchemaMason run.
- Four interactive CREATE confirmations used the maintained lifecycle guard. Each profile has isolated state, lock, log, and deadline. Mock API deadline enforcement passed for all four states; loaded schedules returned exit 0.
- Task SHA-256: `2a2669c5cfb0a260903434c94666a297b1413b666fb97fcb7680ff8740f65843`. Split SHA-256: `731e74dba6d945a6a353a1f0210fc6e42509d06376c6fbe495373fb79d74dc89`.
- Base image: `runpod/pytorch@sha256:cb154fcca15d1d6ce858cfa672b76505e30861ef981d28ec94bd44168767d853`. Runtime upgrade verified first on Qwen3-8B: torch 2.9.0+cu128, transformers 4.57.1, xgrammar 0.2.8, llguidance 1.9.1.
- Strict BF16 CUDA kernel test passed first on Qwen3-8B. Native build and model-specific synthetic four-arm smoke gates precede every full 240-cell worker. Synthetic smoke attempts are disjoint from scheduled cells.
- Config: `/tmp/schemamason-experimental-configuration.md`; four-pod user override applied. BF16, strict determinism, greedy, seed 0, reasoning disabled, one attempt per scheduled cell.
- Raw results stay remote until synced. Per-worker `source-sha256.json` records the actual checkout, including pre-existing uncommitted changes.
- Launch scripts: `scripts/setup_schemamason_runpod.sh`, `scripts/run_schemamason_runpod.sh`. Profiles: `~/.runpod_idle_guard/schemamason-20261208-{qwen8b,qwen14b,mistral7b,mistralnemo}.env`.
- Stop each completed/failed worker using the maintained guard `--stop`, which syncs and verifies before stopping. Hash verification of raw artifacts must be recorded before final analysis. No destructive termination requested.
