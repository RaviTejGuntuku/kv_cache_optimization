"""Local read-only stage timings for a saved B-kb_1028 artifact."""
import json,glob,subprocess,time,tempfile,hashlib
from pathlib import Path
from implementation.run_semantic_tasks import RUNTIME
bundle=sorted(glob.glob('experiments/results/20261129_targeted60_l40s/shard-*/bundles/B-kb_1028_Normalized__ours__*.json'))[-1]
a=json.load(open(bundle))['payload']['artifact'];v=json.load(open('experiments/results/20261129_targeted60_l40s/shard-0/vocabulary.json'))
rows=[]
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'a.json';p.write_text(json.dumps(a));start=time.perf_counter()
 proc=subprocess.Popen([str(RUNTIME),str(p),'--interactive-stream'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
 def cmd(x):
  start=time.perf_counter();proc.stdin.write(json.dumps(x)+'\n');proc.stdin.flush();r=json.loads(proc.stdout.readline());return r,time.perf_counter()-start
 try:
  event=json.loads(proc.stdout.readline());setup=time.perf_counter()-start
  _,registration=cmd(dict(op='register_vocabulary',vocabulary=v['vocabulary'],eos_id=v['eos_id']))
  for label,target in [('initial',None),('inside_first_string','{"provisioner":"'),('after_first_value','{"provisioner":"kubernetes.io/aws-ebs"'),('inside_optional_key','{"provisioner":"kubernetes.io/aws-ebs","')]:
   advance=0
   if target is not None:
    prefix=bytes(event['prefix_bytes']);assert target.encode().startswith(prefix),(target,prefix)
    event,advance=cmd(dict(op='accept',bytes=list(target.encode()[len(prefix):])))
   times=[];counts=[]
   for _ in range(3):
    mask,seconds=cmd(dict(op='mask'));times.append(seconds);counts.append(sum(mask['allowed']))
   row=dict(stage=label,prefix=bytes(event['prefix_bytes']).decode(),live=event['live_continuations'],accept_seconds=advance,mask_seconds=times,legal_tokens=counts)
   rows.append(row);print(json.dumps(row),flush=True)
 finally:proc.stdin.close();proc.terminate();proc.wait()
print(json.dumps(dict(setup_seconds=setup,registration_seconds=registration,runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),rows=rows)),flush=True)
