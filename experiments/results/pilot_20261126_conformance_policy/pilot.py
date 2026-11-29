import os,re,signal,subprocess,time
from pathlib import Path
import requests
root=Path('/root/kv_cache_research');snap=root/'conformance-v20-snapshot';previous=root/'collection-v17-snapshot'
env=dict(os.environ,HF_HOME='/workspace/huggingface',HF_HUB_OFFLINE='1',TVM_FFI_DISABLE_TORCH_C_DLPACK='1',SCHEMA_RUNTIME=str(snap/'implementation/build-linux/schema-runtime'))
subprocess.run(['python','-m','unittest','implementation.tests.test_unrestricted','implementation.tests.test_mask_union','implementation.tests.test_model_prompt','implementation.tests.test_live_comparison','-q'],cwd=snap,env=env,check=True)
print('WAIT for frozen v18 open-key pilot',flush=True)
while Path('/proc/52404').exists():time.sleep(5)
assert 'DONE v18 open-key pilot' in (root/'open-keys-v18-snapshot/pilot.log').read_text(),'v18 pilot failed'
pid=int(re.findall(r'RESTART v17 backend PID (\d+)',(previous/'pilot.log').read_text())[-1])
process=Path('/proc')/str(pid)
assert b'implementation.gpu.hole_server' in (process/'cmdline').read_bytes()
assert (process/'cwd').resolve()==previous
os.kill(pid,signal.SIGTERM)
for _ in range(60):
 if not process.exists():break
 time.sleep(1)
else:raise RuntimeError('Previous backend did not stop')
log=open(snap/'hole-server.log','ab')
server=subprocess.Popen(['python','-u','-m','implementation.gpu.hole_server','--model','Qwen/Qwen3-8B','--revision','b968826d9c46dd6066d109eabc6255188de91218','--vocabulary',str(root/'interface-v15-snapshot/vocabulary-8b.json'),'--port','8780'],cwd=snap,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('START v20 backend PID',server.pid,flush=True)
for _ in range(120):
 if server.poll() is not None:raise RuntimeError('New backend exited')
 try:
  health=requests.get('http://127.0.0.1:8780/',timeout=2);health.raise_for_status()
  if 'conformance_only' in health.json().get('supported_completion_policies',[]):break
 except requests.RequestException:pass
 time.sleep(5)
else:raise RuntimeError('Conformance backend not ready')
print('START T08 conformance-only smoke',flush=True)
subprocess.run(['python','-u','-m','implementation.gpu.compare_interfaces','--tasks','T08','--conformance-only','--max-tokens','2048','--numeric-profile','{"significant_digits":16,"min_order":-12,"max_order":12}','--output','experiments/results/pilot_20261126_conformance_policy/comparison.json'],cwd=snap,env=env,check=True)
print('DONE conformance-only smoke; v20 backend remains available',flush=True)
