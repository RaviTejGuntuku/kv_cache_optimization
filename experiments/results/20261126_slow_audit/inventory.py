"""Reconstruct the exact fourteen-schema slow recheck queue, without compiling."""
import json
from collections import Counter
from pathlib import Path
from benchmarking.grammar_headroom.audit_conservative_conditionals import schemas
OUT=Path(__file__).parent
old=[json.loads(x) for x in open('experiments/results/20261126_mvp_v34/corpus2208/results.jsonl')]
wanted={(r['benchmark'],r['id']) for r in old if r['compiler_result']['status']=='not_completed'}
loaded=[(m,s) for m,s in schemas() if (m['benchmark'],m['id']) in wanted]
loaded.sort(key=lambda pair:len(json.dumps(pair[1])))
done={r['schema_sha256'] for r in map(json.loads,open('experiments/results/20261126_gpu_checkpoint/slow_schema_rechecks.jsonl'))}
def walk(schema,path='#'):
    if not isinstance(schema,dict):return
    yield path,schema
    for key in ['properties','patternProperties','$defs','definitions','dependentSchemas']:
        for name,child in schema.get(key,{}).items():
            yield from walk(child,path+'/'+key+'/'+name.replace('~','~0').replace('/','~1'))
    for key in ['items','additionalItems','additionalProperties','unevaluatedProperties','unevaluatedItems','contains','propertyNames','if','then','else','not']:
        child=schema.get(key)
        if isinstance(child,list):
            for index,value in enumerate(child):yield from walk(value,path+'/'+key+'/'+str(index))
        else:yield from walk(child,path+'/'+key)
    for key in ['allOf','anyOf','oneOf','prefixItems']:
        for index,child in enumerate(schema.get(key,[])):yield from walk(child,path+'/'+key+'/'+str(index))
rows=[]
for index,(meta,schema) in enumerate(loaded):
    nodes=list(walk(schema));patterns=[dict(path=path,pattern=node['pattern'],minLength=node.get('minLength'),maxLength=node.get('maxLength')) for path,node in nodes if 'pattern' in node]
    counts=Counter(key for _,node in nodes for key in node)
    row=dict(meta,selected_order=index+1,schema_bytes=len(json.dumps(schema)),status='compiled' if meta['schema_sha256'] in done else 'interrupted' if meta['id']=='Github_hard/o62065' else 'unstarted',patterns=patterns,schema_nodes=len(nodes),keyword_counts=dict(counts))
    rows.append(row)
    if meta['id']=='flag-schema.json':(OUT/'flag-schema.json').write_text(json.dumps(schema,indent=2)+'\n')
(OUT/'inventory.json').write_text(json.dumps(rows,indent=2)+'\n')
for row in rows:
    if row['status']!='compiled':print(row['id'],row['schema_nodes'],'nodes',len(row['patterns']),'patterns',flush=True)
