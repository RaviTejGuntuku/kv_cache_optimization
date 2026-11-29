"""Stage pinned model files using I/O only, without loading models or using GPUs."""
import argparse
import concurrent.futures
from huggingface_hub import snapshot_download
from benchmarking.grammar_headroom.schema_stress_protocol import MODELS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',required=True)
    parser.add_argument('--skip-first',action='store_true')
    args=parser.parse_args()
    models=MODELS[1:] if args.skip_first else MODELS
    def fetch(model):
        print('PREFETCH_START',model['id'],flush=True)
        path=snapshot_download(model['id'],revision=model['revision'],cache_dir=args.cache,
                               allow_patterns=['*.json','model*.safetensors','tokenizer.model*','*.tiktoken'],
                               max_workers=4)
        print('PREFETCH_DONE',model['id'],path,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,models))


if __name__=='__main__':
    main()
