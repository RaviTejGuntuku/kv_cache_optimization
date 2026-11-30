"""Compile feature-rich upstream candidates; no wall-time or plan-size rejection."""
import collections, hashlib, json, shutil, subprocess, tempfile, time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
source=ROOT/'implementation/_build/default/compiler/compile.exe';binary_hash=hashlib.sha256(source.read_bytes()).hexdigest()
work=Path(tempfile.mkdtemp(prefix='featurecoverage-compiler-'));binary=work/'compile.exe';shutil.copy2(source,binary)
pool=json.loads((HERE/'source_pool.json').read_text())['tasks']
xg={r['id']:r for r in json.loads((HERE/'pool_xgrammar.json').read_text())['results']}
def interesting(t):
 tags=set(t['active_feature_tags'])
 return xg[t['id']]['status']=='rejected' or bool(tags & {'conditional_then','conditional_else','uniqueItems_scalars','uniqueItems_records','multipleOf','minProperties','maxProperties','patternProperties','oneOf','allOf','anyOf'}) or ('pattern' in tags and bool(tags&{'minLength','maxLength'}))
tasks=[t for t in pool if interesting(t)]
profile=dict(significant_digits=16,min_order=-12,max_order=12)
limits=dict(max_value_bytes=4096,max_items=16,max_properties=16,max_key_bytes=128,max_recursive_calls=128)
rows=[];report=dict(compiler_sha256=binary_hash,numeric_profile=profile,generation_limits=limits,results=rows,timeout=None,compile_cutoff=None)
for task in sorted(tasks,key=lambda t:(xg[t['id']]['status']!='rejected',t['id'])):
 schema=work/'schema.json';schema.write_text(json.dumps(task['schema']))
 out=HERE/'compiler_outputs'/f'{task["id"]}.json';out.parent.mkdir(exist_ok=True)
 err=out.with_suffix('.stderr');start=time.monotonic()
 with out.open('wb') as stdout,err.open('wb') as stderr:
  proc=subprocess.run([str(binary),str(schema),'schema',json.dumps(profile),json.dumps(limits)],stdout=stdout,stderr=stderr)
 row=dict(id=task['id'],schema_sha256=task['schema_sha256'],seconds=time.monotonic()-start,returncode=proc.returncode,stdout_bytes=out.stat().st_size,raw_output_file=str(out.relative_to(HERE)),stderr=err.read_text())
 try:
  obj=json.loads(out.read_text());row['status']=obj.get('status','accepted' if proc.returncode==0 else 'rejected')
  if proc.returncode:row['diagnostic']=obj
  else:row['artifact_sha256']=hashlib.sha256(out.read_bytes()).hexdigest()
 except Exception as e:row.update(status='process_or_protocol_error',error=str(e))
 rows.append(row);(HERE/'pool_ours.json').write_text(json.dumps(report,indent=2)+'\n')
 print(len(rows),len(tasks),row['id'],row['status'],round(row['seconds'],3),flush=True)
report['summary']=dict(collections.Counter(r['status'] for r in rows));(HERE/'pool_ours.json').write_text(json.dumps(report,indent=2)+'\n')
