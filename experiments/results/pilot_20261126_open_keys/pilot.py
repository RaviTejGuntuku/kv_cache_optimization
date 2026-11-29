import json,os,subprocess,time
from pathlib import Path
import requests
root=Path('/root/kv_cache_research');snap=root/'open-keys-v18-snapshot';previous=root/'collection-v17-snapshot'
env=dict(os.environ,SCHEMA_RUNTIME=str(snap/'implementation/build-linux/schema-runtime'))
subprocess.run(['python','-m','unittest','implementation.tests.test_open_key_masks','implementation.tests.test_workbench','implementation.tests.test_benchmark_tasks','-q'],cwd=snap,env=env,check=True)
print('WAIT for frozen v17 comparison and backend',flush=True)
while Path('/proc/51641').exists():time.sleep(5)
raw=json.loads((previous/'experiments/results/pilot_20261126_collections/comparison.json').read_text())
assert len(raw['results'])==25,'Incomplete v17 comparison'
assert 'DONE v17 comparison 0' in (previous/'pilot.log').read_text(),'v17 failed'
for attempt in range(120):
 try:
  health=requests.get('http://127.0.0.1:8780/',timeout=2);health.raise_for_status()
  if health.json().get('ready'):break
 except requests.RequestException:pass
 time.sleep(5)
else:raise RuntimeError('v17 backend not ready')
print('START v18 original open-object tasks; unchanged v17 mask backend',flush=True)
subprocess.run(['python','-u','-m','implementation.gpu.compare_interfaces','--tasks','T02','T07','--styles','prefix','--max-tokens','2048','--numeric-profile','{"significant_digits":16,"min_order":-12,"max_order":12}','--output','experiments/results/pilot_20261126_open_keys/comparison.json'],cwd=snap,env=env,check=True)
print('DONE v18 open-key pilot',flush=True)
