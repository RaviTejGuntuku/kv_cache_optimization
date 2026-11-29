"""Same-policy baseline follow-up; waits for the frozen original-suite run."""
import json,os,signal,subprocess,time
from pathlib import Path
root=Path('/root/kv_cache_research/draft7-v21-snapshot')
folder=root/'experiments/results/pilot_20261126_draft7'
output=folder/'baselines-conformance.json'
assert not output.exists()
print('WAIT for original-suite client 56802',flush=True)
while Path('/proc/56802').exists():time.sleep(5)
report=json.loads((folder/'full-conformance.json').read_text())
assert {r['id'] for r in report['results']}=={f'T{i:02}' for i in range(1,25)}
assert len(report['results'])==24 and report['completion_policy']=='conformance_only'
assert 'DONE all 24 unchanged original tasks' in (root/'full-pilot.log').read_text()
for pid in [55570,55723]:
 process=Path('/proc')/str(pid)
 if not process.exists():continue
 assert (process/'cwd').resolve()==Path('/root/kv_cache_research/compact-string-v20-snapshot')
 assert any(s in (process/'cmdline').read_bytes() for s in [b'implementation.gpu.hole_server',b'mask-server'])
 os.kill(pid,signal.SIGTERM)
for _ in range(60):
 if not Path('/proc/55570').exists():break
 time.sleep(1)
else:raise RuntimeError('Diagnostic model backend did not stop')
env=dict(os.environ,HF_HOME='/workspace/huggingface',HF_HUB_OFFLINE='1',TVM_FFI_DISABLE_TORCH_C_DLPACK='1',SCHEMA_RUNTIME=str(root/'implementation/build-linux/schema-runtime'))
print('START all 24 tasks across plain, XGrammar fixed/any order, strict llguidance',flush=True)
subprocess.run(['python','-u','-m','implementation.live_comparison','--model','Qwen/Qwen3-8B','--revision','b968826d9c46dd6066d109eabc6255188de91218','--systems','plain','xgrammar','xgrammar_any_order','llguidance','--conformance-only','--max-tokens','2048','--numeric-profile','{"significant_digits":16,"min_order":-12,"max_order":12}','--output',str(output)],cwd=root,env=env,check=True)
print('DONE same-policy original-suite baselines',flush=True)
