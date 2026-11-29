"""Sequential CPU preflight; no automatic compiler time limit."""
import json,hashlib,subprocess,time,shutil
from pathlib import Path
OUT=Path(__file__).parent
manifest=Path('experiments/specs/expanded_comparison/tasks.json')
tasks=json.loads(manifest.read_text())['tasks']
profile=dict(significant_digits=16,min_order=-12,max_order=12)
for label,source in [('compiler','implementation/_build/default/compiler/compile.exe'),('runtime','implementation/build/schema-runtime')]:
 shutil.copy2(source,OUT/label)
meta=dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),numeric_profile=profile,max_output_bytes=32768,max_recursive_calls=128,automatic_timeout=None,build_hashes={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in ['compiler','runtime']},scope='Independent CPU correctness preflight, not GPU performance measurement')
(OUT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');(OUT/'answers.json').write_text('[]')
for i,task in enumerate(sorted(tasks,key=lambda t:t['selection_group']=='anchor15')):
 start=time.monotonic();(OUT/'schema.json').write_text(json.dumps(task['schema']))
 print('START',i+1,task['id'],flush=True)
 with (OUT/'raw.json').open('w') as stdout,(OUT/'stderr.txt').open('w') as stderr:
  p=subprocess.Popen([str(OUT/'compiler'),str(OUT/'schema.json'),'32768',json.dumps(profile),'{"max_recursive_calls":128}'],stdout=stdout,stderr=stderr)
  (OUT/'active.json').write_text(json.dumps(dict(id=task['id'],pid=p.pid,started=time.time(),index=i+1,stage='compile')))
  code=p.wait()
 elapsed=time.monotonic()-start
 record=dict(id=task['id'],schema_sha256=task['schema_sha256'],compile_seconds=elapsed,exit_code=code,raw_bytes=(OUT/'raw.json').stat().st_size)
 if code<0:record.update(status='unresolved',reason='Manually interrupted process; not schema rejection')
 else:
  try:
   result=json.loads((OUT/'raw.json').read_text());artifact=result.pop('artifact',None);record.update(result)
   if artifact is not None:
    data=json.dumps(artifact,separators=(',',':')).encode();record.update(artifact_bytes=len(data),artifact_sha256=hashlib.sha256(data).hexdigest());(OUT/'artifact.json').write_bytes(data)
    print('VALIDATE',task['id'],'artifact_bytes',len(data),flush=True)
    with (OUT/'native.json').open('w') as stdout,(OUT/'native-stderr.txt').open('w') as stderr:
     p=subprocess.Popen([str(OUT/'runtime'),str(OUT/'artifact.json'),str(OUT/'answers.json')],stdout=stdout,stderr=stderr)
     (OUT/'active.json').write_text(json.dumps(dict(id=task['id'],pid=p.pid,started=time.time(),index=i+1,stage='native')))
     rc=p.wait()
    try:
     n=json.loads((OUT/'native.json').read_text());record['native_initial_state']={k:n[k] for k in ['status','kind','code','message','output_bytes'] if k in n};record['native_accepted']=n.get('status') in ['need_input','success']
    except ValueError:record['native_initial_state']=dict(exit_code=rc);record['native_accepted']=False
    (OUT/'artifact.json').unlink();(OUT/'native.json').unlink();del artifact,data
  except ValueError:record.update(status='process_failure',stderr=(OUT/'stderr.txt').read_text()[:2000])
 with (OUT/'results.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
 (OUT/'active.json').unlink(missing_ok=True);(OUT/'raw.json').unlink()
 print('DONE',task['id'],record.get('status'),record.get('code'),round(elapsed,3),flush=True)
print('ALL_DONE',flush=True)
