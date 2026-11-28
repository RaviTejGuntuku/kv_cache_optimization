"""Download exact indexed model shards without pruning any cache files."""
import json
import os
from pathlib import Path
import shutil
import time
from huggingface_hub import model_info, hf_hub_download, snapshot_download
from ..headroom44_model_files import select_files
from ..structured_generation_protocol import MODEL_REGISTRY
from .request import write


def main():
    root = Path(os.environ['HF_HOME'])
    root.mkdir(parents=True, exist_ok=True)
    plans = []
    for model, revision in MODEL_REGISTRY:
        sizes = {f.rfilename:f.size for f in model_info(model, revision=revision, files_metadata=True).siblings}
        index = json.loads(Path(hf_hub_download(model, 'model.safetensors.index.json', revision=revision)).read_text())
        files = select_files(sizes, index)
        snapshot = root/'hub'/('models--'+model.replace('/', '--'))/'snapshots'/revision
        plans.append(dict(model=model, revision=revision, files=files,
                          missing_bytes=sum(sizes[n] for n in files if not (snapshot/n).exists())))
    if sum(p['missing_bytes'] for p in plans)+(20<<30) > shutil.disk_usage(root).free:
        raise RuntimeError('Insufficient model-cache disk space, including 20 GiB reserve')
    write(root.parent/('download-plan-'+str(time.time_ns())+'.json'), plans)
    for p in plans:
        print('DOWNLOAD_START', p['model'], flush=True)
        snapshot_download(p['model'], revision=p['revision'], allow_patterns=p['files'])
        print('DOWNLOAD_DONE', p['model'], flush=True)


if __name__ == '__main__':
    main()
