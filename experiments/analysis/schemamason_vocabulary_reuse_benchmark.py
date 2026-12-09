"""CPU vocabulary conversion/serialization timing using the synced pilot vocabulary."""
import hashlib
import json
from pathlib import Path
import statistics
import time
from transformers import AutoTokenizer
from implementation.prepared_local_vocabulary import PreparedLocalVocabulary
from implementation.prompt_model_catalog import PINS
from implementation.run_semantic_tasks import exact_json


def main():
    path=Path('experiments/results/schemamason-performance-20261208/raw/2wsht7gif0k1rr/__remote_paths/workspace/schemamason-perf/results/measured/rep-0/optimized/vocabulary.json')
    raw=path.read_bytes();data=json.loads(raw)
    vocabulary=[v.encode('utf-8') if isinstance(v,str) else bytes(v) for v in data['vocabulary']]
    model='mistralai/Mistral-Nemo-Instruct-2407'
    tok=AutoTokenizer.from_pretrained(model,revision=PINS[model],local_files_only=True)
    eos={data['eos_id']}
    start=time.perf_counter();prepared=PreparedLocalVocabulary(vocabulary,tok)
    prepare_seconds=time.perf_counter()-start
    def baseline():
        pieces=[bytes(v) for v in vocabulary]
        for token in set(tok.all_special_ids)|eos:
            if 0 <= token < len(pieces):pieces[token]=b''
        return pieces,exact_json(dict(op='register_vocabulary',vocabulary=[list(v) for v in pieces],eos_ids=sorted(eos)))
    expected_pieces,expected=baseline()
    pieces,payload=prepared.registration(eos)
    assert tuple(expected_pieces)==pieces and expected==payload
    observations={'baseline':[],'prepared':[]}
    for repeat in range(5):
        for variant in (('baseline','prepared') if repeat%2==0 else ('prepared','baseline')):
            start=time.perf_counter()
            pieces,payload=baseline() if variant=='baseline' else prepared.registration(eos)
            elapsed=time.perf_counter()-start
            assert tuple(pieces)==tuple(expected_pieces) and payload==expected
            observations[variant].append(elapsed)
    report=dict(scope='CPU conversion and serialization only; excludes pipe transfer, native registration and model execution',
        model=model,revision=PINS[model],vocabulary_path=str(path),vocabulary_sha256=hashlib.sha256(raw).hexdigest(),
        vocabulary_size=len(vocabulary),eos_ids=sorted(eos),payload_bytes=len(expected.encode()),
        payload_sha256=hashlib.sha256(expected.encode()).hexdigest(),payloads_exactly_equal=True,
        added_prepare_seconds=prepare_seconds,retained_prefix_bytes=len(prepared.prefix.encode()),
        repetitions=5,order='alternated, after one unmeasured equality comparison',seconds=observations,
        mean_seconds={k:statistics.mean(v) for k,v in observations.items()},
        median_seconds={k:statistics.median(v) for k,v in observations.items()})
    out=Path('experiments/results/schemamason-vocabulary-reuse-20261209');out.mkdir(exist_ok=True)
    (out/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
