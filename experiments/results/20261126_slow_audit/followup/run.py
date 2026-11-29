"""Sequential unchanged-schema rechecks. No automatic compile timeout."""
import hashlib,json,subprocess,time,gzip
from pathlib import Path
from benchmarking.grammar_headroom.audit_conservative_conditionals import schemas
OUT=Path(__file__).parent
inventory=json.loads((OUT.parent/'inventory.json').read_text())
wanted={r['schema_sha256']:r for r in inventory if r['status']=='unstarted' and r['id']!='flag-schema.json'}
loaded={m['schema_sha256']:(m,s) for m,s in schemas() if m['schema_sha256'] in wanted}
binary=OUT/'compiler-frozen';binary.write_bytes(Path('implementation/_build/default/compiler/compile.exe').read_bytes());binary.chmod(0o755)
digest=hashlib.sha256(binary.read_bytes()).hexdigest()
profile=dict(significant_digits=16,min_order=-12,max_order=12)
(OUT/'metadata.json').write_text(json.dumps(dict(compiler_sha256=digest,numeric_profile=profile,max_output_bytes=8192,max_recursive_calls=128,automatic_timeout=None,selected=[r for r in inventory if r['schema_sha256'] in wanted]),indent=2)+'\n')
for index,row in enumerate(sorted(wanted.values(),key=lambda r:r['selected_order'])):
    meta,schema=loaded[row['schema_sha256']]
    assert hashlib.sha256(json.dumps(schema,sort_keys=True).encode()).hexdigest()==meta['schema_sha256']
    case=OUT/f'case-{index+1}';case.mkdir(exist_ok=True)
    source=case/'schema.json';source.write_text(json.dumps(schema))
    start=time.perf_counter();raw=case/'raw.json';err=case/'stderr.txt'
    print('START',index+1,meta['benchmark'],meta['id'],flush=True)
    with raw.open('w') as stdout,err.open('w') as stderr:
        process=subprocess.Popen([str(binary),str(source),'8192',json.dumps(profile)],stdout=stdout,stderr=stderr)
        (OUT/'active.json').write_text(json.dumps(dict(pid=process.pid,id=meta['id'],case=str(case),started=time.time()))+'\n')
        code=process.wait()
    elapsed=time.perf_counter()-start
    try:
        result=json.loads(raw.read_bytes());result.pop('artifact',None)
    except (ValueError,UnicodeDecodeError):
        result=dict(status='unresolved' if code<0 else 'process_failure',exit_code=code,stderr=err.read_text()[:2000])
    if code<0:result=dict(status='unresolved',exit_code=code,note='Process externally stopped; no rejection or unsatisfiability conclusion')
    record=dict(meta,compiler_sha256=digest,elapsed_seconds=elapsed,result=result,exit_code=code,raw_bytes=raw.stat().st_size,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
    compressed=gzip.compress(raw.read_bytes(),mtime=0);(case/'raw.json.gz').write_bytes(compressed);raw.unlink()
    with (OUT/'results.jsonl').open('a') as output:output.write(json.dumps(record)+'\n')
    print('DONE',meta['id'],result,'seconds',elapsed,flush=True)
(OUT/'active.json').unlink(missing_ok=True)
print('ALL_DONE',flush=True)
