"""Find unchanged source-bearing candidates, independent of model outcomes."""
import collections, hashlib, importlib.metadata, json, os, time
from pathlib import Path
import xgrammar as xgr
from jsonschema import Draft202012Validator
from experiments.specs.feature_extraction60_candidate.build import fetch,parse,digest,active_features,Validator,BENCH_REV,MD_REV
HERE=Path(__file__).resolve().parent
rows=[];excluded=[];sources=[]
for dataset,revision,filename,suite in [('aviv1ron1/Benchson',BENCH_REV,'create/train.jsonl','benchson_train'),('aviv1ron1/Benchson',BENCH_REV,'create/test.jsonl','benchson_test'),('mdonigian/json-schema-compliance-benchmark',MD_REV,'json_schema_compliance.jsonl','mdonigian')]:
 data,provenance=fetch(dataset,revision,filename);sources.append(provenance)
 for line in data.decode().splitlines():
  r=json.loads(line)
  if suite=='mdonigian' and r['style']!='extraction':continue
  id=r.get('name',r.get('id'));schema=parse(r['schema']);reference=parse(r.get('reference_json',r.get('reference_output')));source=r.get('description',r.get('prompt'))
  try:
   dialect=schema.get('$schema') if isinstance(schema,dict) else None
   if dialect and '2020-12' not in dialect:
    excluded.append(dict(id=suite+'-'+id,reason='explicit_other_dialect',dialect=dialect));continue
   Draft202012Validator.check_schema(schema)
   errors=list(Validator(schema).iter_errors(reference))
   if errors:
    excluded.append(dict(id=suite+'-'+id,reason='reference_schema_invalid',errors=[str(e)[:300] for e in errors]));continue
   features=active_features(schema,reference)
  except Exception as e:
   excluded.append(dict(id=suite+'-'+id,reason=type(e).__name__,error=str(e)[:400]));continue
  rows.append(dict(id=suite+'-'+id,upstream_id=id,suite=suite,schema=schema,reference=reference,input_text=source,upstream_record=r,provenance=provenance,original_record_line=line,schema_sha256=digest(schema),input_sha256=hashlib.sha256(source.encode()).hexdigest(),upstream_record_sha256=digest(r),active_constraints=features,active_feature_tags=sorted({x['feature'] for x in features})))
(HERE/'source_pool.json').write_text(json.dumps(dict(sources=sources,tasks=rows,excluded=excluded),indent=2)+'\n')
info=xgr.TokenizerInfo([bytes([i]) for i in range(256)]+[b'<eos>'],stop_token_ids=[256])
compiler=xgr.GrammarCompiler(info,max_threads=1,cache_enabled=False)
results=[];report=dict(version=importlib.metadata.version('xgrammar'),strict_mode=False,any_order=False,max_threads=1,cache_enabled=False,tokenizer='256 byte tokens plus EOS',results=results)
for task in rows:
 row=dict(id=task['id'],schema_sha256=task['schema_sha256'])
 log=HERE/'pool_logs'/f'{task["id"]}.log';log.parent.mkdir(exist_ok=True)
 start=time.monotonic();old=os.dup(2)
 with log.open('w') as f:
  os.dup2(f.fileno(),2)
  try:
   grammar=xgr.Grammar.from_json_schema(task['schema'],strict_mode=False,any_order=False)
   row['conversion_seconds']=time.monotonic()-start
   compiled=compiler.compile_grammar(grammar)
   row.update(status='accepted',seconds=time.monotonic()-start)
  except Exception as exc:row.update(status='rejected',error_type=type(exc).__name__,error=str(exc),seconds=time.monotonic()-start)
  finally:os.dup2(old,2);os.close(old)
 row['diagnostics']=log.read_text();results.append(row)
 (HERE/'pool_xgrammar.json').write_text(json.dumps(report,indent=2)+'\n')
 print(len(results),len(rows),row['id'],row['status'],round(row['seconds'],3),row.get('error','')[:120],flush=True)
