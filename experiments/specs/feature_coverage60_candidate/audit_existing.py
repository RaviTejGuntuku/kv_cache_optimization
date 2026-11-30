"""CPU audit of unchanged upstream tasks; no GPU, prompt edits, or schema rewrites."""
import contextlib, hashlib, importlib.metadata, json, os, time
from pathlib import Path
import xgrammar as xgr
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SOURCE=ROOT/'experiments/specs/feature_extraction60_candidate/tasks.json'
info=xgr.TokenizerInfo([bytes([i]) for i in range(256)]+[b'<eos>'],stop_token_ids=[256])
compiler=xgr.GrammarCompiler(info,max_threads=1,cache_enabled=False)
rows=[]
report=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),xgrammar_version=importlib.metadata.version('xgrammar'),settings=dict(strict_mode=False,any_order=False,max_threads=1,cache_enabled=False,vocabulary='256 byte tokens plus EOS'),results=rows)
for task in json.loads(SOURCE.read_text())['tasks']:
 row=dict(id=task['id'],schema_sha256=task['schema_sha256'])
 log=HERE/'existing_logs'/f'{task["id"]}.log';log.parent.mkdir(exist_ok=True)
 start=time.monotonic()
 old=os.dup(2)
 with log.open('w') as f:
  os.dup2(f.fileno(),2)
  try:
   grammar=xgr.Grammar.from_json_schema(task['schema'],strict_mode=False,any_order=False)
   row['conversion_seconds']=time.monotonic()-start
   compiled=compiler.compile_grammar(grammar)
   row.update(status='accepted',seconds=time.monotonic()-start)
  except Exception as exc:row.update(status='rejected',error_type=type(exc).__name__,error=str(exc),seconds=time.monotonic()-start)
  finally:os.dup2(old,2);os.close(old)
 row['diagnostics']=log.read_text()
 rows.append(row)
 (HERE/'existing60_xgrammar.json').write_text(json.dumps(report,indent=2)+'\n')
 print(len(rows),row['id'],row['status'],round(row['seconds'],3),row.get('error','')[:150],flush=True)
