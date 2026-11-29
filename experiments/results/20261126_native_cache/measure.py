import json,subprocess,time
from pathlib import Path
schema='/tmp/schema-mask-perf/context-scalar.json'
compiled=json.loads(subprocess.check_output(['/tmp/schema-mvp-gpu-checkpoint/default/compiler/compile.exe',schema,'8192'],text=True))
plan=compiled['artifact']['plan']
spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=8192)
p=subprocess.Popen(['implementation/build/mask-server','studies/results/runpod_guard_sync/9fsaomsmkdp0uq/__remote_paths/workspace/schema-session/vocabulary.json'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
def send(**r):
 t=time.perf_counter();p.stdin.write(json.dumps(r)+'\n');p.stdin.flush();out=json.loads(p.stdout.readline());return out,time.perf_counter()-t
for i in range(3):
 result,t=send(op='compile',id=str(i),spec=spec);print('compile',i,t,result,flush=True)
 for j in range(2):
  result,t=send(op='start',id=f'{i}-{j}',domain=str(i),max_tokens=256,max_value_bytes=7959);print('start',i,j,t,result['status'],len(result.get('allowed',[])),flush=True)
  send(op='cancel',id=f'{i}-{j}',generation=result['generation'])
 send(op='drop',id=str(i))
p.stdin.close();p.wait()
