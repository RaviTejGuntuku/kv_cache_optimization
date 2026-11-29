import os,subprocess
from pathlib import Path
root=Path('/root/kv_cache_research/draft7-v21-snapshot')
output=root/'experiments/results/pilot_20261126_draft7/full-conformance.json'
assert not output.exists()
env=dict(os.environ,SCHEMA_RUNTIME=str(root/'implementation/build-linux/schema-runtime'))
print('START all 24 unchanged original tasks; conformance-only; no retries',flush=True)
subprocess.run(['python','-u','-m','implementation.gpu.compare_interfaces','--tasks']+[f'T{i:02}' for i in range(1,25)]+['--conformance-only','--max-tokens','2048','--numeric-profile','{"significant_digits":16,"min_order":-12,"max_order":12}','--output',str(output)],cwd=root,env=env,check=True)
print('DONE all 24 unchanged original tasks',flush=True)
