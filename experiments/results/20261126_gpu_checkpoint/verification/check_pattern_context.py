import json,copy,subprocess
from pathlib import Path
from transformers import AutoTokenizer
from implementation.live_comparison import BaselineMask
from implementation.schema_validation import validator_for
root=Path('experiments/results/20261126_gpu_checkpoint')
manifest=json.load(open('experiments/specs/mvp_first_results_15.json'))
schema=next(t['schema'] for t in manifest['tasks'] if t['id']=='benchmark-stress-35')
raw=json.load(open(root/'gpu/full-2048.json'))
row=next(r for r in raw['results'] if r['id']=='benchmark-stress-35' and r['system']=='xgrammar_any_order')
value=row['result']['value'];item=value['parameters']['pii'][1]
item_schema=schema['properties']['parameters']['properties']['pii']['items']
scalar_schema=item_schema['properties']['json']['properties']['schemaCriterion']
scalar=item['json']['schemaCriterion']
tokenizer=AutoTokenizer.from_pretrained('implementation/build/tokenizers/qwen3-4b',local_files_only=True)
valid='iglu:a/b/c/1-0-0'
good_value=copy.deepcopy(value);good_value['parameters']['pii'][1]['json']['schemaCriterion']=valid
good_item=copy.deepcopy(item);good_item['json']['schemaCriterion']=valid
cases=[('original_whole_schema_invalid',schema,value),('original_whole_schema_valid',schema,good_value),('extracted_item_schema_invalid',item_schema,item),('extracted_item_schema_valid',item_schema,good_item),('extracted_scalar_schema_invalid',scalar_schema,scalar),('extracted_scalar_schema_valid',scalar_schema,valid)]
results=[]
for name,s,v in cases:
 mask=BaselineMask('xgrammar_any_order',s,tokenizer,len(tokenizer))
 accepted=mask.matcher.accept_string(json.dumps(v,ensure_ascii=False,separators=(',',':')))
 complete=accepted and mask.matcher.accept_token(tokenizer.eos_token_id)
 result=dict(case=name,schema=s,value=v,schema_valid=validator_for(s).is_valid(v),xgrammar_admits_complete_value=complete)
 results.append(result);print(name,result['schema_valid'],complete,flush=True)
p=Path('/tmp/schema-mask-perf/context-scalar.json');p.write_text(json.dumps(scalar_schema))
compiled=json.loads(subprocess.check_output(['/tmp/schema-mvp-gpu-checkpoint/default/compiler/compile.exe',str(p),'8192'],text=True))
plan=compiled['artifact']['plan']
for r in results:
 if not r['case'].startswith('extracted_scalar'):continue
 q=0
 for byte in json.dumps(r['value'],ensure_ascii=False).encode():
  if q<0:break
  q=plan['transitions'][q][byte]
 r['our_compiled_scalar_dfa_accepts']=q>=0 and plan['accepting'][q]
(root/'pattern_context_probe.json').write_text(json.dumps(dict(scope='CPU matcher replay, not model generation; extracted cases are diagnostic variants, not new benchmark scores',results=results),indent=2)+'\n')
