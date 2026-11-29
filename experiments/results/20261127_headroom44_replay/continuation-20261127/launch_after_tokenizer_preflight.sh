#!/usr/bin/env bash
# Preserve the failed tokenizer import and three successful synthetic checks.
# Verify the repaired fourth check; do not rerun any successful smoke or case.
set -euo pipefail
cd /root/kv_cache_research
export HF_HOME=/workspace/huggingface TOKENIZERS_PARALLELISM=false PYTHONPATH=.
export SCHEMA_COMPILER="$PWD/implementation/_build/default/compiler/compile.exe"
export SCHEMA_RUNTIME="$PWD/implementation/build-linux/schema-runtime"
export SCHEMA_SOURCE_COMMIT=${1:?Deployment commit required}
deadline=${2:?Approved session deadline required}
python - <<'PY'
import json
from pathlib import Path
from implementation.headroom_replay import MODEL_REGISTRY
root = Path('/workspace/headroom-replay/continuation-20261127/smoke')
for i, (model, revision) in enumerate(MODEL_REGISTRY):
    path = root / (f'gpu-{i}.json' if i != 2 else 'gpu-2-protobuf-fixed.json')
    row = json.loads(path.read_text())
    assert row['model'] == model and row['revision'] == revision, path
    assert row['result']['result']['status'] == 'success', path
    assert row['result']['schema_valid'] is True, path
print('ALL_FOUR_SYNTHETIC_CHECKS_VERIFIED')
PY
python /workspace/headroom-replay/continuation-20261127/verify_restored.py
exec bash implementation/gpu/continue_headroom_four.sh /workspace/headroom-replay \
    "$deadline" continuation-current-20261127
