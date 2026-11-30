#!/usr/bin/env bash
# Run only in the explicitly selected new experiment environment, never a frozen run.
set -euo pipefail
python - <<'PY'
import platform, torch
assert platform.system() == 'Linux', 'NF4 GPU setup is Linux-only'
assert torch.__version__.split('+')[0].startswith('2.8.'), torch.__version__
assert torch.version.cuda == '12.8', torch.version.cuda
PY
# No dependency resolver changes to Torch, Transformers, CUDA, or existing models.
python -m pip install --no-deps 'bitsandbytes==0.48.2'
python - <<'PY'
import bitsandbytes, torch
assert bitsandbytes.__version__ == '0.48.2'
print({'bitsandbytes':bitsandbytes.__version__,'torch':torch.__version__,'cuda':torch.version.cuda})
PY
