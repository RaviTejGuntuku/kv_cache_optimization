import os,subprocess,json,hashlib
from pathlib import Path
root=Path('/root/kv_cache_research/draft7-v21-snapshot')
folder=root/'experiments/results/pilot_20261126_draft7';folder.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,SCHEMA_RUNTIME=str(root/'implementation/build-linux/schema-runtime'))
assert not (folder/'conformance.json').exists()
files=['implementation/_build/default/compiler/compile.exe','implementation/build-linux/schema-runtime','implementation/model_prompt.py','implementation/run_semantic_tasks.py']
(folder/'manifest.json').write_text(json.dumps(dict(source='e7109646',artifact_version='value-plan-v21',backend='compact-string-v20-snapshot, native mask patch 0cf07ff8',hashes={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}),indent=2)+'\n')
for policy,args in [('conformance',['--conformance-only']),('source-grounded',['--styles','concise'])]:
 print('START unchanged T04',policy,flush=True)
 subprocess.run(['python','-u','-m','implementation.gpu.compare_interfaces','--tasks','T04','--max-tokens','2048','--numeric-profile','{"significant_digits":16,"min_order":-12,"max_order":12}','--output',str(folder/(policy+'.json'))]+args,cwd=root,env=env,check=True)
 print('DONE T04',policy,flush=True)
