"""Replay saved model hole responses through fresh/cached compilation, without GPU."""
import hashlib
import json
from decimal import Decimal
from pathlib import Path
import time
from implementation.live_pilot import execute
from implementation.run_semantic_tasks import COMPILED_SCHEMA_CACHE,COMPILER,RUNTIME,exact_json

root=Path('experiments/results/20261126_parallel_integration')
manifest_path=Path('experiments/specs/mvp_first_results_15.json')
raw_path=Path('experiments/results/20261126_gpu_checkpoint/gpu/full-2048.json')
manifest=json.loads(manifest_path.read_text(),parse_float=Decimal)
raw=json.loads(raw_path.read_text(),parse_float=Decimal)
original={r['id']:r for r in raw['results'] if r['system']=='ours_local_masks'}
report=dict(scope='CPU scripted replay of saved GPU hole responses; no new model generation or GPU timings.',
    compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
    manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),rows=[])
for task in manifest['tasks']:
    old=original[task['id']]
    case=dict(id=task['id'],schema=task['schema'],task=task['input']['prompt_or_description'],source='',
              max_output_bytes=8192,numeric_profile=raw['numeric_profile'])
    COMPILED_SCHEMA_CACHE.clear()
    row=dict(id=task['id'],runs=[])
    for label in ('cold','cached'):
        expected=iter(old['trace']);consumed=[]
        def provider(packet,decision):
            prior=next(expected)
            assert packet['target']==prior['packet']['target'],(packet['target'],prior['packet']['target'])
            consumed.append(prior['wire'])
            return dict(wire=prior['wire'])
        started=time.perf_counter()
        output=execute(case,provider)
        assert next(expected,None) is None
        assert output['schema_valid'] is True
        assert output['result']['value']==old['result']['value']
        row['runs'].append(dict(mode=label,seconds=time.perf_counter()-started,holes=len(consumed),
                               schema_valid=True,original_value_identical=True,cache=COMPILED_SCHEMA_CACHE.info()))
    assert row['runs'][1]['cache']['hits']==1
    report['rows'].append(row)
    (root/'cached-runtime-replay.json').write_text(exact_json(report)+'\n')
    print('PASS',task['id'],'cold + cached',flush=True)
assert len(report['rows'])==15
print('COMPLETE 15/15 cold and cached values identical',flush=True)
