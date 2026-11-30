"""Mutate reference instances, never task schemas/inputs; test EOS-admissibility on CPU."""
import copy,hashlib,importlib.metadata,json,os,time
from pathlib import Path
import xgrammar as xgr
from experiments.specs.feature_extraction60_candidate.build import Validator,digest
HERE=Path(__file__).resolve().parent

def path(pointer):
 return [x.replace('~1','/').replace('~0','~') for x in pointer.split('/')[1:]]
def get(value,p):
 for k in p:value=value[int(k)] if isinstance(value,list) else value[k]
 return value
def set_value(value,p,new):
 if not p:return new
 target=get(value,p[:-1]);key=int(p[-1]) if isinstance(target,list) else p[-1];target[key]=new;return value
def ordered(value,schema,root):
 if isinstance(schema,dict) and '$ref' in schema and schema['$ref'].startswith('#/'):
  try:schema={**get(root,path(schema['$ref'][1:])),**{k:v for k,v in schema.items() if k!='$ref'}}
  except (KeyError,IndexError,ValueError):pass
 if isinstance(value,dict):
  props=schema.get('properties',{}) if isinstance(schema,dict) else {}
  keys=[k for k in props if k in value]+[k for k in value if k not in props]
  return {k:ordered(value[k],props.get(k,{}),root) for k in keys}
 if isinstance(value,list):
  items=schema.get('items',{}) if isinstance(schema,dict) else {}
  return [ordered(v,items,root) for v in value]
 return value

def mutations(t):
 ref=t['reference'];root=t['schema']
 for event in t['active_constraints']:
  tag=event['feature'];sp=path(event['schema_pointer']);ip=path(event['instance_pointer'])
  if tag not in {'conditional_then','conditional_else','uniqueItems_scalars','uniqueItems_records','multipleOf','minLength','maxLength','minProperties','maxProperties'}:continue
  node=get(root,sp[:-1]);v=get(ref,ip)
  candidates=[]
  if tag.startswith('conditional'):
   branch=node.get('then' if tag.endswith('then') else 'else',{})
   if isinstance(v,dict) and isinstance(branch,dict):
    for key in branch.get('required',[]):
     if key in v:
      nv=copy.deepcopy(v);del nv[key];candidates.append((f'remove_conditionally_required_{key}',nv))
    for key,sub in branch.get('properties',{}).items():
     if key in v and isinstance(sub,dict) and 'const' in sub:
      for replacement in [False,True,None,'violating-constant',0,1]:
       if replacement!=sub['const']:
        nv=copy.deepcopy(v);nv[key]=replacement;candidates.append((f'violate_conditional_const_{key}',nv))
  elif tag.startswith('uniqueItems') and isinstance(v,list) and v:
   nv=copy.deepcopy(v)
   if len(v)>1:nv[1]=copy.deepcopy(v[0])
   else:nv.append(copy.deepcopy(v[0]))
   candidates.append(('duplicate_item',nv))
  elif tag=='multipleOf' and isinstance(v,(int,float)) and not isinstance(v,bool):
   divisor=node['multipleOf']
   for delta in [divisor/2,-divisor/2,divisor/3]:candidates.append(('nonmultiple',v+delta))
  elif tag in {'minLength','maxLength'} and isinstance(v,str) and 'pattern' in node:
   if tag=='minLength' and node[tag]>0:candidates.append(('shorten_pattern_string',v[:node[tag]-1]))
   if tag=='maxLength':candidates += [('extend_pattern_string',v+(v[-1:] or 'a')*(node[tag]+1)),('repeat_pattern_string',(v or 'a')*(node[tag]+1))]
  elif tag=='minProperties' and isinstance(v,dict):
   n=max(0,node[tag]-1);candidates.append(('under_object_cardinality',dict(list(v.items())[:n])))
  elif tag=='maxProperties' and isinstance(v,dict):
   nv=copy.deepcopy(v)
   for i in range(node[tag]+1):nv[f'probe_extra_{i}']=0
   candidates.append(('over_object_cardinality',nv))
  for name,nv in candidates:
   mutated=set_value(copy.deepcopy(ref),ip,nv)
   errors=list(Validator(root).iter_errors(mutated))
   if errors:yield dict(feature=tag,mutation=name,schema_pointer=event['schema_pointer'],instance_pointer=event['instance_pointer'],instance=mutated,independent_validation_errors=[dict(keyword=e.validator,path=list(e.absolute_path),schema_path=list(e.absolute_schema_path),message=e.message) for e in errors])

pool=json.loads((HERE/'source_pool.json').read_text())['tasks']
xg={r['id']:r for r in json.loads((HERE/'pool_xgrammar.json').read_text())['results']}
info=xgr.TokenizerInfo([bytes([i]) for i in range(256)]+[b'<eos>'],stop_token_ids=[256]);compiler=xgr.GrammarCompiler(info,max_threads=1,cache_enabled=False)
rows=[];report=dict(xgrammar_version=importlib.metadata.version('xgrammar'),strict_mode=False,any_order=False,max_threads=1,eos_id=256,scope='CPU grammar-admission diagnostics, NOT observed model outputs. Extraction inputs/schemas unchanged.',results=rows)
for task in pool:
 cases=list(mutations(task))
 if not cases or xg[task['id']]['status']!='accepted':continue
 compiled=compiler.compile_grammar(xgr.Grammar.from_json_schema(task['schema'],strict_mode=False,any_order=False))
 def admits(instance):
  variants=[('original_reference_order',instance),('schema_property_order',ordered(instance,task['schema'],task['schema']))]
  for order,value in variants:
   wire=json.dumps(value,separators=(',',':'),ensure_ascii=False)
   matcher=xgr.GrammarMatcher(compiled)
   if matcher.accept_string(wire) and matcher.accept_token(256):return dict(order=order,wire=wire,sha256=hashlib.sha256(wire.encode()).hexdigest())
  return None
 row=dict(id=task['id'],schema_sha256=task['schema_sha256'],reference_independently_valid=Validator(task['schema']).is_valid(task['reference']),reference_admission=admits(task['reference']),tested_mutations=len(cases),admitted_invalid=[])
 for candidate in cases:
  acceptance=admits(candidate['instance'])
  if acceptance:row['admitted_invalid'].append({**candidate,'xgrammar_admission':acceptance})
 rows.append(row);(HERE/'enforcement_probes.json').write_text(json.dumps(report,indent=2)+'\n')
 print(len(rows),row['id'],'mutations',len(cases),'admitted_invalid',len(row['admitted_invalid']),flush=True)
