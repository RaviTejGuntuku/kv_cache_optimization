"""CPU-only M255 admission replay. No model weights, generation, or GPU calls."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from transformers import AutoTokenizer
from implementation.prepared_schema import PreparedSchema
from implementation.context_admission import ByteChatTokenizer, ContextAdmission, ContextAdmissionError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    study = root/'experiments/results/20261130_feature60_comparison'
    case_path = root/'experiments/specs/feature_coverage60_candidate/cases/mdonigian-eval-255.json'
    raw = json.loads(case_path.read_text())
    policy = json.loads((study/'pod-b/main/mistral7/rep-0/preparation/mdonigian-eval-255__ours__cold.json').read_text())['completion_policy']
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        vocab = Path(tmp)/'vocab.json'
        vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]], eos_id=256)))
        handle = PreparedSchema.prepare(raw['schema'],vocab,ByteChatTokenizer(),257,
                                        completion_policy=policy,measure_mass=False)
        try:
            case = dict(handle._prepared['case'],task=raw['input']['prompt_or_description'],source='')
            for shard, name in (('pod-a','qwen8'),('pod-a','qwen14'),('pod-b','mistral7'),('pod-b','nemo12')):
                old_path = study/shard/'main'/name/'rep-0/evaluations/mdonigian-eval-255__ours__resident.json'
                old = json.loads(old_path.read_text())
                model = old['model']
                window = old['calls'][0]['context_budget']['model_context_tokens']
                tokenizer = AutoTokenizer.from_pretrained(model,revision=old['model_revision'],local_files_only=True)
                for mode in ('sequential','independent'):
                    try:
                        certificate = ContextAdmission(handle.artifact,handle.manifest['semantic_index_capacity'],
                            case,tokenizer,window,mode=mode,model_id=model,schema_context='omit').certificate
                    except ContextAdmissionError as error:
                        certificate = error.certificate
                    records.append(dict(model=model,mode=mode,certificate=certificate))
                    print(model,mode,certificate['status'],certificate['required_context_tokens'],flush=True)
        finally:
            handle.close()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(dict(scope='CPU context admission only; no semantic accuracy measurement',
            task_id=raw['id'],source_sha256=hashlib.sha256(case_path.read_bytes()).hexdigest(),
            completion_policy=policy,records=records),stream,indent=2)


if __name__ == '__main__':
    main()
