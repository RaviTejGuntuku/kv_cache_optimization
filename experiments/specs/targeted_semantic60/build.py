"""Deterministic, outcome-blind targeted workload selection from pinned upstream records."""
import json
from pathlib import Path

def parse(x):return json.loads(x) if isinstance(x,str) else x

def estimate(s,v,root,seen=()):
 if not isinstance(s,dict):s={}
 if '$ref' in s:
  ref=s['$ref']
  if ref.startswith('#/') and ref not in seen:
   n=root
   try:
    for k in ref[2:].split('/'):n=n[k.replace('~1','/').replace('~0','~')]
    s={**n,**{k:x for k,x in s.items() if k!='$ref'}}
   except (KeyError,TypeError):pass
 if 'const' in s or len(s.get('enum',[]))==1:return (len(json.dumps(v)),0,1)
 if isinstance(v,dict):
  fixed=2+max(0,len(v)-1);choices=0;constants=0
  props=s.get('properties',{});req=s.get('required',[])
  for k,x in v.items():
   fixed+=len(json.dumps(k))+1 if k in props else 1
   if k not in props:choices+=1
   if k not in req:choices+=1
   a,b,c=estimate(props.get(k,{}),x,root,seen);fixed+=a;choices+=b;constants+=c
  return fixed,choices,constants
 if isinstance(v,list):
  fixed=2+max(0,len(v)-1);choices=int(s.get('minItems')!=s.get('maxItems') or 'minItems' not in s);constants=0
  for i,x in enumerate(v):
   sub=s.get('prefixItems',[])[i] if i<len(s.get('prefixItems',[])) else s.get('items',{})
   a,b,c=estimate(sub,x,root,seen);fixed+=a;choices+=b;constants+=c
  return fixed,choices,constants
 return 0,1,0

import gzip, hashlib, collections
from implementation.schema_validation import validator_for
from benchmarking.grammar_headroom.experiment_inspector import schema_features
OUT=Path(__file__).parent
BENCH_URL='https://huggingface.co/datasets/aviv1ron1/Benchson/resolve/7962b0947f7d96eb3a0e6b9b928d939c7f3061a6/create/test.jsonl'
MD_URL='https://huggingface.co/datasets/mdonigian/json-schema-compliance-benchmark/resolve/0435570007cd6f06b2775021d23d8547e2eb6e3a/json_schema_compliance.jsonl'
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def load(name):return list(map(json.loads,gzip.decompress((OUT/(name+'.jsonl.gz')).read_bytes()).decode().splitlines()))
def profile(t):
 a,b,c=estimate(t['schema'],t['reference'],t['schema'])
 return dict(estimated_deterministic_characters=a,estimated_decisions=b,constant_occurrences=c,characters_per_decision=a/max(1,b),reference_characters=len(json.dumps(t['reference'])))
def valid(t):
 try:
  errors=list(validator_for(t['schema']).iter_errors(t['reference']))
  return None if not errors else errors[0].message
 except Exception as e:return str(e)
def main():
 pool=[];excluded=[]
 for source,name,url in [('benchson','benchson-create-test',BENCH_URL),('mdonigian','mdonigian',MD_URL)]:
  for r in load(name):
   if source=='mdonigian' and r['style']!='extraction':continue
   s=parse(r['schema']);ref=parse(r['reference_json']) if source=='benchson' else r['reference_output']
   if isinstance(s,dict) and s.get('$schema') not in (None,'https://json-schema.org/draft/2020-12/schema','https://json-schema.org/draft/2020-12/schema#'):
    excluded.append(dict(id=r.get('name',r.get('id')),reason='Different explicitly declared dialect'));continue
   identity=r['name'] if source=='benchson' else r['id']
   t=dict(id=('B-' if source=='benchson' else 'M-')+identity,benchmark=source,upstream_id=identity,schema=s,reference=ref,upstream_record=r,
    schema_origin='original',task_origin='original',prompt_origin='Unchanged upstream description/prompt',reference_origin='Unchanged upstream reference',
    input=dict(kind='create_by_description' if source=='benchson' else 'extraction',prompt_or_description=r['description'] if source=='benchson' else r['prompt']),
    provenance=dict(source_url=url,source_file_sha256=hashlib.sha256(gzip.decompress((OUT/(name+'.jsonl.gz')).read_bytes())).hexdigest()),
    semantic_scoring=dict(status='Per-field rubric audit pending; source context is authoritative'),target_outcome='valid_task_completion')
   t.update(schema_sha256=digest(s),input_sha256=digest(t['input']),upstream_record_sha256=digest(r),selection_profile=profile(t));pool.append(t)
 original=json.loads((OUT/'original_review_selection.json').read_text())
 manifests={k:json.loads(Path(v).read_text())['tasks'] for k,v in {'expanded':'experiments/specs/expanded_comparison/tasks.json','additions':'experiments/specs/paper_additions/tasks.json'}.items()}
 old={k:next(t for t in manifests[k.split('/')[0]] if t['id']==k.split('/')[1]) for k in original['final']}
 old_hashes={digest(t['schema']) for t in old.values()}
 selected=[];seen=set();families=collections.Counter()
 # Rank without timing, compiler acceptance, or generated-output inputs.
 for t in sorted(pool,key=lambda t:(-t['selection_profile']['characters_per_decision'],t['id'])):
  if len(selected)==20:break
  family=(t['upstream_record']['category'] if t['benchmark']=='mdonigian' else ('calculate_area' if t['upstream_id'].startswith('calculate_area_') else t['upstream_id'].split('_')[0]))
  if t['selection_profile']['estimated_decisions']>12:continue
  if families[family]>=4 or t['schema_sha256'] in seen:continue
  err=valid(t)
  if err:excluded.append(dict(id=t['id'],reason='Upstream reference not independently valid',detail=err));continue
  t.update(stratum='performance_opportunity',selection_reason='Top structural proxy: reference-path deterministic characters per estimated decision; at most four per upstream category/family; at most 12 estimated decisions (sampling stratum only, not compiler limit). No measured outcomes used.',prior_exposure='Schema in original 60' if t['schema_sha256'] in old_hashes else 'New to original 60; no claim of model training holdout')
  selected.append(t);seen.add(t['schema_sha256']);families[family]+=1
 rich={'if','oneOf','anyOf','allOf','uniqueItems','contains','dependentRequired','dependentSchemas'}
 for stratum,count,predicate in [('rich_constraints',25,lambda t:bool(rich & set(schema_features(t['schema'])))),('extraction_control',15,lambda t:not bool(rich & set(schema_features(t['schema']))))]:
  candidates=[(k,t) for k,t in old.items() if predicate(t)]
  # Original order is retained. If necessary fill from unchanged upstream tasks.
  candidates += [('upstream/'+t['id'],t) for t in sorted(pool,key=lambda t:t['id']) if predicate(t)]
  added=0
  for key,original_task in candidates:
   if added==count:break
   t=json.loads(json.dumps(original_task));h=digest(t['schema'])
   if h in seen:continue
   err=valid(t)
   if err:excluded.append(dict(id=t['id'],reason='Upstream reference not independently valid',detail=err));continue
   t.update(stratum=stratum,schema_sha256=h,input_sha256=digest(t['input']),selection_profile=profile(t),selection_reason='Retain original cohort order within prespecified structural stratum; upstream ID fallback if needed.',previous_key=key)
   selected.append(t);seen.add(h);added+=1
  assert added==count,(stratum,added)
 assert len(selected)==60 and len(seen)==60 and len({t['id'] for t in selected})==60
 manifest=dict(version='targeted-semantic60-v1',status='IDs selected before new GPU runs; semantic rubrics pending',scope='Targeted workload, not representative corpus sampling or guaranteed performance wins',tasks=selected)
 (OUT/'tasks.json').write_text(json.dumps(manifest,indent=2)+'\n')
 inventory=dict(tasks=60,by_stratum=dict(collections.Counter(t['stratum'] for t in selected)),by_benchmark=dict(collections.Counter(t['benchmark'] for t in selected)),retained_schema_count=len(seen & old_hashes),new_schema_count=len(seen-old_hashes),upstream_pool_size=len(pool),exclusions=excluded,manifest_sha256=digest(manifest))
 (OUT/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
 (OUT/'selection_audit.json').write_text(json.dumps([dict(id=t['id'],stratum=t['stratum'],profile=t['selection_profile'],schema_sha256=t['schema_sha256'],reason=t['selection_reason']) for t in selected],indent=2)+'\n')
 selection=json.loads((OUT/'original_review_selection.json').read_text());selection['original_final']=selection['final'];selection['final']=['targeted/'+t['id'] for t in selected];selection['status']='Revised targeted 60: 20 performance opportunities, 25 rich constraints, 15 extraction controls; semantic rubrics pending.'
 Path('experiments/specs/sequential_mask_comparison/review_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
 print(json.dumps({k:v for k,v in inventory.items() if k!='exclusions'},indent=2))
if __name__=='__main__':main()
