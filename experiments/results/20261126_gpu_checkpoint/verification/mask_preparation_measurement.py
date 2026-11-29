import json,subprocess,time,hashlib
from pathlib import Path
from implementation.mask_client import MaskClient
raw=json.load(open('experiments/results/20261126_gpu_checkpoint/gpu/full-2048.json'))
r=next(r for r in raw['results'] if r['id']=='benchmark-stress-35' and r['system']=='ours_local_masks')
t=next(t for t in r['trace'] if t['packet']['target'].endswith('schemaCriterion'))
p=Path('/tmp/schema-mask-perf/schema.json');p.write_text(json.dumps(t['packet']['schema_constraints']['local']))
compiler='/tmp/schema-mvp-gpu-checkpoint/default/compiler/compile.exe'
out=json.loads(subprocess.check_output([compiler,str(p),'8192'],text=True))
plan=out['artifact']['plan'];vocab=Path('implementation/build/tokenizers/qwen3-4b/bytes.json')
results=[]
for name in ['before','after']:
 binary=Path('/tmp/schema-mask-perf/mask-'+name)
 with MaskClient(vocab,binary) as client:
  start=time.perf_counter();response=client.command(op='compile',id='pattern',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=7959));elapsed=time.perf_counter()-start
  assert response['status']=='compiled',response
  snapshots=[]
  for tokens,limit in [(1,7959),(8,40),(256,7959),(256,30)]:
   state=client.command(op='start',id=str(len(snapshots)),domain='pattern',max_tokens=tokens,max_value_bytes=limit)
   snapshots.append(dict(tokens=tokens,bytes=limit,status=state['status'],allowed=state['allowed']))
  results.append(dict(variant=name,seconds=elapsed,binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),snapshots=snapshots))
  print(name,elapsed,flush=True)
assert results[0]['snapshots']==results[1]['snapshots']
for r in results:
 r['snapshot_sha256']=hashlib.sha256(json.dumps(r.pop('snapshots'),sort_keys=True).encode()).hexdigest()
report=dict(scope='Local CPU Release builds, one cold sample each, same vocabulary/domain; not GPU or serving throughput',schema=t['packet']['schema_constraints']['local'],schema_path=t['packet']['target'],vocabulary_sha256=hashlib.sha256(vocab.read_bytes()).hexdigest(),byte_limit=7959,results=results)
Path('experiments/results/20261126_gpu_checkpoint/mask_preparation_cpu.json').write_text(json.dumps(report,indent=2)+'\n')
