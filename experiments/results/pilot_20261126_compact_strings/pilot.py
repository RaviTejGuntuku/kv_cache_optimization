import os,subprocess,time,json,hashlib
from pathlib import Path
import requests
root=Path('/root/kv_cache_research');snap=root/'compact-string-v20-snapshot'
env=dict(os.environ,HF_HOME='/workspace/huggingface',HF_HUB_OFFLINE='1',TVM_FFI_DISABLE_TORCH_C_DLPACK='1',SCHEMA_RUNTIME=str(snap/'implementation/build-linux/schema-runtime'))
result=snap/'experiments/results/pilot_20261126_compact_strings'
result.mkdir(parents=True,exist_ok=True)
assert not (result/'comparison.json').exists()
files=['implementation/build-linux/schema-runtime','implementation/build-linux/mask-server','implementation/runtime/mask_session.hpp','implementation/runtime/bounded_string_mask.hpp']
(result/'manifest.json').write_text(json.dumps(dict(base_source='b8319001',mask_patch='0cf07ff8',artifact_version='value-plan-v20',hashes={f:hashlib.sha256((snap/f).read_bytes()).hexdigest() for f in files}),indent=2)+'\n')
log=open(snap/'compact-hole-server.log','ab')
server=subprocess.Popen(['python','-u','-m','implementation.gpu.hole_server','--model','Qwen/Qwen3-8B','--revision','b968826d9c46dd6066d109eabc6255188de91218','--vocabulary',str(root/'interface-v15-snapshot/vocabulary-8b.json'),'--port','8780'],cwd=snap,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('START compact mask backend PID',server.pid,flush=True)
for _ in range(120):
 if server.poll() is not None:raise RuntimeError('New backend exited')
 try:
  health=requests.get('http://127.0.0.1:8780/',timeout=2);health.raise_for_status()
  if 'conformance_only' in health.json().get('supported_completion_policies',[]):break
 except requests.RequestException:pass
 time.sleep(5)
else:raise RuntimeError('Conformance backend not ready')
print('START unchanged T08 conformance-only smoke',flush=True)
subprocess.run(['python','-u','-m','implementation.gpu.compare_interfaces','--tasks','T08','--conformance-only','--max-tokens','2048','--numeric-profile','{"significant_digits":16,"min_order":-12,"max_order":12}','--output',str(result/'comparison.json')],cwd=snap,env=env,check=True)
print('DONE compact string smoke',flush=True)
