import json,collections,hashlib
from pathlib import Path
from urllib.parse import unquote
import networkx as nx
import warnings
from jsonschema.validators import validator_for
from benchmarking.grammar_headroom.study_catalog import load_catalog

def measure(schema):
 g=nx.DiGraph();nodes={};unresolved=[]
 def resolve(ref):
  if ref=='#':return schema,()
  if ref.startswith('#/'):
   tokens=[p.replace('~1','/').replace('~0','~') for p in unquote(ref[2:]).split('/')];v=schema;path=[]
   for p in tokens:
    key=int(p) if isinstance(v,list) else p;path.append(key);v=v[key]
   return v,tuple(path)
  raise ValueError(ref)
 def visit(node,path):
  if path in nodes:return
  nodes[path]=node;g.add_node(path)
  if not isinstance(node,dict):return
  def edge(child,childpath,weight):
   if isinstance(child,(dict,bool)):g.add_edge(path,childpath,weight=weight);visit(child,childpath)
  kind=node.get('type');types=set(kind if isinstance(kind,list) else [kind])
  for key in ['properties','patternProperties']:
   if kind is None or 'object'in types:
    for name,child in node.get(key,{}).items():edge(child,path+(key,name),1)
  for key in ['items','additionalItems','additionalProperties','unevaluatedItems','unevaluatedProperties','contains']:
   if key in ['items','additionalItems','unevaluatedItems','contains'] and kind is not None and 'array'not in types:continue
   if key in ['additionalProperties','unevaluatedProperties'] and kind is not None and 'object'not in types:continue
   child=node.get(key)
   if isinstance(child,list):
    for i,v in enumerate(child):edge(v,path+(key,i),1)
   else:edge(child,path+(key,),1)
  if kind is None or 'array'in types:
   for i,child in enumerate(node.get('prefixItems',[])):edge(child,path+('prefixItems',i),1)
  for key in ['allOf','anyOf','oneOf']:
   for i,child in enumerate(node.get(key,[])):edge(child,path+(key,i),0)
  for key in ['if','then','else','not','propertyNames']:edge(node.get(key),path+(key,),0)
  for key in ['dependentSchemas','dependencies']:
   for name,child in node.get(key,{}).items():edge(child,path+(key,name),0)
  for key in ['$ref','$dynamicRef']:
   if key in node:
    try:child,childpath=resolve(node[key]);edge(child,childpath,0)
    except (ValueError,KeyError,IndexError,TypeError):unresolved.append(node[key])
 visit(schema,())
 parts=list(nx.strongly_connected_components(g));recursive=any(len(s)>1 or any(g.has_edge(v,v) for v in s) for s in parts)
 dag=nx.condensation(g,parts);mapping=dag.graph['mapping']
 for a,b,d in g.edges(data=True):
  aa,bb=mapping[a],mapping[b]
  if aa!=bb:dag[aa][bb]['weight']=max(dag[aa][bb].get('weight',0),d['weight'])
 dist={v:0 for v in dag};branchdist={v:0 for v in dag}
 branch=lambda n:isinstance(n,dict) and any(len(n.get(k,[]))>=2 for k in ['anyOf','oneOf'])
 for v in nx.topological_sort(dag):
  branchdist[v]+=int(any(branch(nodes[p]) for p in dag.nodes[v]['members']))
  for w,d in dag[v].items():dist[w]=max(dist[w],dist[v]+d['weight']);branchdist[w]=max(branchdist[w],branchdist[v])
 kw=collections.Counter();choice_sites=0;choice_alternatives=0;conditional=0;refs=0;property_count=0;maxwidth=0;optional=0;arrays=0
 for n in nodes.values():
  if not isinstance(n,dict):continue
  for k in n:kw[k]+=1
  for k in ['anyOf','oneOf']:
   if len(n.get(k,[]))>=2:choice_sites+=1;choice_alternatives+=len(n[k])
  conditional+=int(any(k in n for k in ['if','dependentRequired','dependentSchemas','dependencies']))
  refs+=int('$ref'in n or '$dynamicRef'in n)
  props=n.get('properties',{});property_count+=len(props);maxwidth=max(maxwidth,len(props));optional+=len(set(props)-set(n.get('required',[]) if isinstance(n.get('required',[]),list) else []))
  arrays+=int(n.get('type')=='array' or 'items'in n or 'prefixItems'in n)
 return dict(max_data_depth=None if recursive else max(dist.values()),acyclic_component_depth=max(dist.values()),recursive=recursive,choice_sites=choice_sites,choice_alternatives=choice_alternatives,max_choice_depth=max(branchdist.values()),conditional_sites=conditional,allof_sites=kw['allOf'],ref_sites=refs,reachable_schema_nodes=len(nodes),declared_properties=property_count,optional_properties=optional,max_object_width=maxwidth,array_sites=arrays,unresolved_refs=unresolved,keywords=dict(kw))

def main():
 from benchmarking.grammar_headroom.plot_study_summary import eligible,full_context
 warnings.filterwarnings('ignore',category=DeprecationWarning)
 tasks=json.load(open('experiments/data/schema-json-followup/tasks.json'))['tasks'];results=[]
 for t in tasks:results.append(dict(task_id=t['task_id'],benchmark=t['benchmark'],stratum=t['stratum'],schema_sha256=hashlib.sha256(json.dumps(t['schema'],sort_keys=True).encode()).hexdigest(),**measure(t['schema'])))
 for t,r in zip(tasks,results):
  validator=validator_for(t['schema'])(t['schema']);valid=[];errors=[]
  for label,value in [('{}',{}),('[]',[]),('null',None),('empty string',''),('0',0),('false',False)]:
   try:
    if validator.is_valid(value):valid.append(label)
   except Exception as error:errors.append(type(error).__name__+': '+str(error)[:160])
  r['valid_trivial_model_schema_values']=valid;r['trivial_check_errors']=sorted(set(errors))
 def summary(rs):
  return dict(tasks=len(rs),accepts_empty_object=sum('{}'in r['valid_trivial_model_schema_values'] for r in rs),accepts_some_trivial_value=sum(bool(r['valid_trivial_model_schema_values']) for r in rs),deep_5=sum(r['recursive'] or r['max_data_depth']>=5 for r in rs),deep_8=sum(r['recursive'] or r['max_data_depth']>=8 for r in rs),choice=sum(r['choice_sites']>0 for r in rs),nested_choices=sum(r['max_choice_depth']>=2 for r in rs),conditionals=sum(r['conditional_sites']>0 for r in rs),recursive=sum(r['recursive'] for r in rs),allof=sum(r['allof_sites']>0 for r in rs),deep_and_branchy=sum((r['recursive'] or r['max_data_depth']>=5) and (r['max_choice_depth']>=2 or r['conditional_sites']>0) for r in rs),unresolved=sum(bool(r['unresolved_refs']) for r in rs))
 summaries={}
 for name in ['BFCL','JSONSchemaBench','SchemaBench']:
  rs=[r for r in results if r['benchmark']==name];summaries[name]=summary(rs)
 for name in ['complex','escape']:
  rs=[r for r in results if r['benchmark']=='SchemaBench' and r['stratum']==name];summaries['SchemaBench '+name]=summary(rs)
 print('FROZEN',json.dumps(summaries,indent=2))
 latest=full_context([r for r in load_catalog(Path('experiments/results'))['rows'] if eligible(r)])
 lookup={r['task_id']:r for r in results};measured={}
 for m in sorted({r['condition']['model']['id'] for r in latest}):
  rs=[lookup[r['condition']['task_id']] for r in latest if r['condition']['model']['id']==m];measured[m]=summary(rs)
 print('MEASURED',json.dumps(measured,indent=2))
 print('HEAVY',[(r['task_id'],r['max_data_depth'],r['recursive'],r['choice_sites']) for r in sorted(results,key=lambda r:(r['max_choice_depth'],r['choice_sites'],r['acyclic_component_depth']),reverse=True)[:9]])
 out=Path('experiments/results/20261107__task_performance_classified/schema_complexity.json');out.write_text(json.dumps(dict(definitions={'depth':'Root depth zero; property/item descent adds one; applicators and resolved local refs add zero. Max over reachable schema paths. Cycles reported separately; deep counts include recursive schemas as potentially deep.','choice':'A reachable anyOf/oneOf with at least two alternatives. allOf is counted separately, not as a choice.','conditional':'A reachable schema node with if, dependentRequired, dependentSchemas or legacy dependencies.','trivial_probe':'Validated {}, [], null, empty string, 0, false against model-facing schema, not augmented exact-copy task requirements.','limitations':'Potential structure, not minimum required output complexity. Optional fields, zero-length arrays and alternatives can allow shallow valid outputs. Counts exclude unreferenced definitions. Recursive SCCs are collapsed for depth/choice-depth lower bounds; no finite max depth claimed. $id resource rebasing and anchors are not resolved; unresolved refs are listed.','deep_and_branchy':'Potential depth>=5 or recursion, AND at least two choice sites along a path or a conditional site.'},frozen_summary=summaries,measured_summary=measured,rows=results),indent=2)+'\n')
if __name__=='__main__':main()
