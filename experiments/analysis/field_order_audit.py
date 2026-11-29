"""Read-only source-order and saved-plan audit; no semantic scoring."""
import json
from pathlib import Path
from collections import Counter

def objects(node,path='#',unique=False):
    if isinstance(node,dict):
        if isinstance(node.get('properties'),dict):
            names=list(node['properties']);required=node.get('required',[])
            grouped=[n for n in names if n in required]+[n for n in names if n not in required]
            yield dict(path=path,declared=names,required_first=grouped,lexical=sorted(names),inside_unique=unique)
        for key,value in node.items():
            yield from objects(value,path+'/'+key,unique or (key in ('items','prefixItems') and node.get('uniqueItems',False)))
    elif isinstance(node,list):
        for i,value in enumerate(node):yield from objects(value,path+'/'+str(i),unique)

def plans(node,path='/plan'):
    if isinstance(node,dict):
        if node.get('op') in ('object','counted_object') and 'slots' in node:
            yield dict(path=path,names=[s['name'] for s in node['slots']],kind=node['op'])
        if node.get('op')=='canonical_dfa' and node.get('shape')=='object':
            yield dict(path=path,kind='canonical_record',schema=json.loads(node['schema_json']))
        for key,value in node.items():
            if key not in ('transitions','token_transitions','schema_json'):yield from plans(value,path+'/'+key)
    elif isinstance(node,list):
        for i,value in enumerate(node):yield from plans(value,path+'/'+str(i))

if __name__=='__main__':
    tasks=json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks'];rows=[]
    for task in tasks:
        obs=list(objects(task['schema']));saved=sorted(Path('experiments/results/20261129_targeted60_l40s').glob('shard-*/bundles/'+task['id']+'__ours__*.json'))
        ps=list(plans(json.loads(saved[-1].read_text())['payload']['artifact'])) if saved else []
        matches=[]
        for p in ps:
            if 'names' in p:
                for o in obs:
                    if set(p['names'])==set(o['declared']) and p['names']!=o['declared']:matches.append(dict(plan=p['path'],schema=o['path'],actual=p['names'],declared=o['declared']))
        rows.append(dict(id=task['id'],source_required_reorders=[o for o in obs if o['required_first']!=o['declared']],source_unique_lexical_reorders=[o for o in obs if o['inside_unique'] and o['lexical']!=o['declared']],saved_plan_reorders=matches,canonical_records=[p for p in ps if p['kind']=='canonical_record'],has_artifact=bool(saved)))
    summary={key:sum(bool(r[key]) for r in rows) for key in ('source_required_reorders','source_unique_lexical_reorders','saved_plan_reorders','canonical_records','has_artifact')}
    print(json.dumps(dict(summary=summary,rows=rows),indent=2))
