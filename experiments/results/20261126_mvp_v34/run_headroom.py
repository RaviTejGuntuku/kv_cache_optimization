"""Recompile retained original headroom cases; preserve archived identities."""
import hashlib,json,subprocess,time
from collections import Counter
from pathlib import Path
from benchmarking.grammar_headroom.draft202012_scope import classify
out=Path('experiments/results/20261126_mvp_v34')
compiler=Path('implementation/_build/default/compiler/compile.exe')
source=Path('experiments/results/20261126_mvp_readiness/headroom44.jsonl')
profile=dict(significant_digits=16,min_order=-12,max_order=12)
rows=[]
with (out/'headroom44.jsonl').open('w') as output:
 for text in source.read_text().splitlines():
  old=json.loads(text); path=Path(old['schema_path']);raw=path.read_bytes()
  assert hashlib.sha256(raw).hexdigest()==old['schema_sha256']
  row={k:old[k] for k in ['id','title','schema_path','schema_sha256','constrained_failure']}
  row['scope']=classify(json.loads(raw))
  if not row['scope']['active']:row['disposition']='archived_dialect'
  else:
   start=time.monotonic()
   process=subprocess.run([str(compiler),str(path),'8192',json.dumps(profile)],capture_output=True,text=True)
   result=json.loads(process.stdout)
   row['compiler_result']={k:v for k,v in result.items() if k!='artifact'}
   row['seconds']=time.monotonic()-start
   row['disposition']='compiled' if result['status']=='compiled' else 'compiler_rejected'
  rows.append(row);output.write(json.dumps(row)+'\n');output.flush();print(row['id'],row['disposition'],flush=True)
summary=dict(counts=dict(Counter(r['disposition'] for r in rows)),
 historical_failure_subset=dict(Counter(r['disposition'] for r in rows if r['constrained_failure'])),
 compiler_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
 max_output_bytes=8192,numeric_profile=profile,max_recursive_calls=128,
 note='Fresh compilation only. Archived source schemas are unchanged and not compiled. No model calls.')
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
