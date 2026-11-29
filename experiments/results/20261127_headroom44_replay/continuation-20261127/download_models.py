"""Download only the pinned inference artifacts; no benchmark attempts."""
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
from implementation.headroom_replay import MODEL_REGISTRY

def download(entry):
    model, revision = entry
    print('DOWNLOAD_START', model, revision, flush=True)
    path = snapshot_download(model, revision=revision, max_workers=4,
        allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*', '*.model',
                        '*.txt', '*.tiktoken', 'chat_template.jinja'])
    print('DOWNLOAD_COMPLETE', model, path, flush=True)

with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(download, MODEL_REGISTRY))
