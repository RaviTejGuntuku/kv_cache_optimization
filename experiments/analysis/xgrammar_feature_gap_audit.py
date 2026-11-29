"""CPU-only separating examples: compilation is not enforcement."""
import importlib.metadata
import json
import subprocess
import tempfile
from pathlib import Path
import xgrammar as xgr
from jsonschema import Draft202012Validator
from implementation.probe_generation import probe

root=Path(__file__).resolve().parents[2]
cases=json.loads((root/'experiments/specs/xgrammar_feature_gap_audit/cases.json').read_text())
info=xgr.TokenizerInfo([bytes([i]) for i in range(256)]+[b'<eos>'],stop_token_ids=[256])
compiler=xgr.GrammarCompiler(info,max_threads=1,cache_enabled=False)
results=[]
for case in cases:
 row={'id':case['id'],'oracle_valid':Draft202012Validator(case['schema']).is_valid(case['valid']),'oracle_invalid':Draft202012Validator(case['schema']).is_valid(case['invalid']),'xgrammar':{}}
 for any_order in [False,True]:
  try:
   grammar=xgr.Grammar.from_json_schema(case['schema'],strict_mode=False,any_order=any_order)
   compiled=compiler.compile_grammar(grammar)
   checks={}
   for which in ['valid','invalid']:
    matcher=xgr.GrammarMatcher(compiled)
    text=json.dumps(case[which],separators=(',',':'))
    ok=matcher.accept_string(text)
    checks[which+'_allowed_through_eos']=bool(ok and matcher.accept_token(256))
   row['xgrammar'][str(any_order)]=checks
  except Exception as exc:row['xgrammar'][str(any_order)]={'compile_error':str(exc)}
 with tempfile.TemporaryDirectory() as tmp:
  source=Path(tmp)/'schema.json';source.write_text(json.dumps(case['schema']))
  p=subprocess.run([str(root/'implementation/_build/default/compiler/compile.exe'),str(source),'8192',json.dumps(dict(significant_digits=16,min_order=-12,max_order=12))],capture_output=True,text=True)
  try:
   value=json.loads(p.stdout);row['ours_compile']={k:value[k] for k in ['status','code','message'] if k in value};row['ours_compile']['returncode']=p.returncode
  except ValueError:row['ours_compile']={'error':p.stderr,'returncode':p.returncode}
 if row['ours_compile'].get('status')=='compiled':
  task=dict(id=case['id'],schema=case['schema'],task='',source='',max_output_bytes=8192,numeric_profile=dict(significant_digits=16,min_order=-12,max_order=12))
  row['ours_runtime']={}
  for which in ['valid','invalid']:
   try:
    outcome=probe(task,case[which]);row['ours_runtime'][which]=outcome
   except Exception as exc:row['ours_runtime'][which]={'probe_error':str(exc)}
 results.append(row)
 print(json.dumps(row),flush=True)
output=root/'experiments/results/20261129_xgrammar_feature_gap_cpu';output.mkdir(exist_ok=True)
(output/'results.json').write_text(json.dumps(dict(xgrammar_version=importlib.metadata.version('xgrammar'),current_source_commit='3fe39321a6f24c90c2cc4fa4519b87e22367bcfc',protocol='CPU byte-vocabulary matcher including EOS; no model generation. Our side uses actual compiler/runtime with scripted candidate steering; reachability, not model quality. Existing tests independently exercise enforcement.',cases=results),indent=2)+'\n')
