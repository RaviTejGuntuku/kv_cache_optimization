"""Select only Transformers' indexed weights and budget model-cache disk space."""
from pathlib import Path
import json
import os
import shutil

METADATA_SUFFIXES = ('.json','.txt','.model','.model.v3','.jinja','.tiktoken')


def select_files(sizes, index):
    weights = set(index['weight_map'].values())
    if not weights or weights-set(sizes):
        raise ValueError('Checkpoint index references missing files')
    metadata = {name for name in sizes if '/' not in name and name.endswith(METADATA_SUFFIXES)}
    return sorted(weights|metadata)


def prepare_downloads():
    from huggingface_hub import model_info, hf_hub_download, snapshot_download
    from .structured_generation_protocol import MODEL_REGISTRY
    root = Path(os.environ['HF_HOME'])
    plans = []
    for model, revision in MODEL_REGISTRY:
        info = model_info(model,revision=revision,files_metadata=True)
        sizes = {f.rfilename:f.size for f in info.siblings}
        index = json.loads(Path(hf_hub_download(model,'model.safetensors.index.json',revision=revision)).read_text())
        files = select_files(sizes,index)
        repo = root/'hub'/('models--'+model.replace('/','--'))
        # The old wildcard also requested consolidated checkpoints, duplicating
        # indexed shards. Remove only those exact, unnecessary public weights.
        needed_blobs = {f.lfs.sha256 for f in info.siblings if f.rfilename in files and f.lfs}
        for f in info.siblings:
            if f.rfilename not in files and f.rfilename.endswith('.safetensors') and f.lfs and f.lfs.sha256 not in needed_blobs:
                link = repo/'snapshots'/revision/f.rfilename
                if link.is_symlink():link.unlink()
                for suffix in ('','.incomplete'):
                    blob = repo/'blobs'/(f.lfs.sha256+suffix)
                    if blob.is_file():blob.unlink()
        missing = sum(sizes[name] for name in files if not (repo/'snapshots'/revision/name).exists())
        plans.append(dict(model=model,revision=revision,files=files,required_bytes=sum(sizes[n] for n in files),missing_bytes=missing))
    available = shutil.disk_usage(root).free
    # Full remaining downloads plus 20 GiB for partial files and raw artifacts.
    required = sum(p['missing_bytes'] for p in plans)+(20<<30)
    if required>available:
        raise RuntimeError(f'Model disk preflight failed: need {required} bytes free, have {available}')
    (root.parent/'headroom44_model_download_plan.json').write_text(json.dumps(plans,indent=2)+'\n')
    for p in plans:
        print('DOWNLOAD_START',p['model'],p['revision'],'required_bytes',p['required_bytes'],flush=True)
        snapshot_download(p['model'],revision=p['revision'],allow_patterns=p['files'])
        print('DOWNLOAD_DONE',p['model'],flush=True)


if __name__=='__main__':prepare_downloads()
