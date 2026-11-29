"""Compile unmodified candidates with a copied fixed compiler; never build or time out."""
import collections,hashlib,json,shutil,subprocess,tarfile,tempfile,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
source=ROOT/'implementation/_build/default/compiler/compile.exe'
binary_hash=hashlib.sha256(source.read_bytes()).hexdigest()
work=Path(tempfile.mkdtemp(prefix='candidate60-compile-'))
compiler=work/'compile.exe';shutil.copy2(source,compiler)
assert hashlib.sha256(compiler.read_bytes()).hexdigest()==binary_hash
profile={'significant_digits':16,'min_order':-12,'max_order':12}
limits={'max_value_bytes':4096,'max_items':16,'max_properties':16,'max_key_bytes':128,'max_recursive_calls':128}
report={'compiler_sha256':binary_hash,'snapshot':str(compiler),'source_path':str(source),
 'mode':'schema','numeric_profile':profile,'generation_limits':limits,
 'note':'Pilot max_json_depth3 is a runtime/preparation setting, not a compiler CLI argument. No tokenizer linking or runtime validation. No compilation timeout.',
 'results':[]}
for task in json.loads((HERE/'tasks.json').read_text())['tasks']:
 schema=work/'schema.json';schema.write_text(json.dumps(task['schema']))
 out=work/(task['id']+'.json');err=work/(task['id']+'.stderr')
 started=time.monotonic()
 with out.open('wb') as stdout,err.open('wb') as stderr:
  proc=subprocess.run([str(compiler),str(schema),'schema',json.dumps(profile),json.dumps(limits)],stdout=stdout,stderr=stderr)
 result={'id':task['id'],'schema_sha256':task['schema_sha256'],'seconds':time.monotonic()-started,
  'returncode':proc.returncode,'stdout_bytes':out.stat().st_size,'raw_output_path':str(out)}
 try:
  obj=json.loads(out.read_text());result['status']=obj.get('status', 'accepted' if proc.returncode==0 else 'rejected')
  if proc.returncode:result['diagnostic']=obj
  else:result['artifact_sha256']=hashlib.sha256(out.read_bytes()).hexdigest()
 except Exception as e:result.update(status='process_or_protocol_error',error=str(e),stderr=err.read_text()[-3000:])
 report['results'].append(result)
 (HERE/'compiler_acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
 print(len(report['results']),task['id'],result['status'],round(result['seconds'],3),flush=True)
archive=HERE/'compiler_outputs.tar.gz'
with tarfile.open(archive,'w:gz') as bundle:
 for result in report['results']:
  bundle.add(result['raw_output_path'],arcname=result['id']+'.json')
report['raw_outputs_archive']={'file':archive.name,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
report['summary']={'outcomes':dict(collections.Counter(r['status'] for r in report['results'])),
                   'total_compile_wall_seconds':sum(r['seconds'] for r in report['results'])}
(HERE/'compiler_acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
