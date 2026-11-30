#!/usr/bin/env bash
# Explicit isolated environment; never mutates the active frozen study stack.
set -euo pipefail
if [[ $# -ne 1 ]]; then
  echo 'Usage: setup_prompt_multimodel.sh NEW_VENV_PATH' >&2
  exit 2
fi
if [[ -e "$1" ]]; then
  echo 'Refusing to alter an existing environment.' >&2
  exit 2
fi
python3 -m venv --system-site-packages "$1"
"$1/bin/python" -m pip install 'transformers==5.0.0' 'tokenizers==0.22.2' 'huggingface-hub==1.33.0' 'typing_extensions==4.15.0'
"$1/bin/python" - <<'PY'
import transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
assert transformers.__version__ == '5.0.0'
assert 'ministral3' in CONFIG_MAPPING
print('Isolated Ministral3 stack ready; no weights downloaded. GPU/model pilot still required.')
PY
