"""Freeze source-backed tasks and per-model prompts before any GPU outcomes."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import requests
import pyarrow.parquet as pq
from jsonschema.validators import validator_for
from transformers import AutoTokenizer
from benchmarking.grammar_headroom.prepare import walk

DATA_REV='5bd0f4640badc6f3f02df796421d21cb0ca0b141'
SCHEMA_REV='99a2b59a46d9a631d9280f051f82f95559515558'
MODELS=['Qwen/Qwen3-4B','Qwen/Qwen3-8B','Qwen/Qwen3-14B']


def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=True).encode()).hexdigest()


def witness(s,root=None,depth=0):
    root=s if root is None else root
    if depth>12 or s is False:raise ValueError('Unsupported witness construction')
    if s is True:return None
    if '$ref' in s:
        ref=s['$ref']
        if not ref.startswith('#/'):raise ValueError('Nonlocal ref')
        target=root
        for k in ref[2:].split('/'):target=target[k.replace('~1','/').replace('~0','~')]
        return witness(target,root,depth+1)
    for key in ['const','default','example']:
        if key in s and validator_for(root)(s).is_valid(s[key]):return s[key]
    if 'enum' in s:return s['enum'][0]
    if any(k in s for k in ['allOf','oneOf','anyOf','not','if']):raise ValueError('Requires manual witness')
    kind=s.get('type','object' if 'properties' in s else 'string')
    if isinstance(kind,list):kind=kind[0]
    if kind=='object':return {k:witness(s.get('properties',{}).get(k,{}),root,depth+1) for k in s.get('required',[])}
    if kind=='array':return [witness(s.get('items',{}),root,depth+1) for _ in range(s.get('minItems',0))]
    if kind=='boolean':return False
    if kind=='null':return None
    if kind in ('integer','number'):
        n=max(0,s.get('minimum',0));exclusive=s.get('exclusiveMinimum',False)
        if isinstance(exclusive,(float,int)) and not isinstance(exclusive,bool):n=max(n,exclusive+1)
        elif exclusive:n+=1
        return n
    for text in ['x'*max(1,s.get('minLength',0)), '', '0'*24,'0123456789abcdef01234567','abc','test','https://example.com','2026-01-01','a@b.com','ABC12','1.0.0']:
        if validator_for(root)(s).is_valid(text):return text
    raise ValueError('No string witness')


def eligible(schema):
    if '$schema' in schema and validator_for(schema,default=None) is None:raise ValueError('Unknown draft')
    validator_for(schema).check_schema(schema)
    if len(json.dumps(schema))>18000:raise ValueError('Prompt size bound')
    for n in walk(schema):
        if any(k in n and not str(n[k]).startswith('#/') for k in ['$ref','$dynamicRef']):raise ValueError('External reference')
        if '$dynamicRef' in n:raise ValueError('Dynamic reference')
    value=witness(schema);validator_for(schema)(schema).validate(value)
    if len(json.dumps(value))<12:raise ValueError('Trivial witness')
    return value


def repeated(schema,value,band,tok):
    record=copy.deepcopy(schema);record.pop('$id',None);record.pop('id',None)
    for n in walk(record):
        if '$ref' in n:n['$ref']='#/definitions/record'+n['$ref'][1:]
    target=900 if band=='medium' else 2400
    count=max(2,math.ceil(target/max(1,len(tok.encode(json.dumps(value,separators=(',',':')))))))
    while True:
        result=[value]*count
        length=len(tok.encode(json.dumps(result,separators=(',',':')),add_special_tokens=False))
        if length>=target:break
        count+=1
    wrapped={'$schema':schema.get('$schema','https://json-schema.org/draft/2020-12/schema'),
             'type':'array','minItems':count,'maxItems':count,'items':{'$ref':'#/definitions/record'},'definitions':{'record':record}}
    validator_for(wrapped).check_schema(wrapped);validator_for(wrapped)(wrapped).validate(result)
    return wrapped,result,{'kind':'fixed_cardinality_array','count':count,'original_schema_sha256':digest(schema),'note':'Benchmark-derived extension, not a native benchmark case. Internal references rebased.'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    revisions={m:requests.get('https://huggingface.co/api/models/'+m,timeout=30).json()['sha'] for m in MODELS}
    tok=AutoTokenizer.from_pretrained(MODELS[0],revision=revisions[MODELS[0]])
    js=[]
    for row in pq.read_table(a.sources/'Github_easy.parquet').to_pylist():
        try:
            s=json.loads(row['json_schema']);v=eligible(s)
            tags=set(k for node in walk(s) for k in node)
            required=s.get('required',[])
            active_pattern=any('pattern' in s.get('properties',{}).get(k,{}) for k in required)
            nested=isinstance(v,dict) and any(isinstance(x,(dict,list)) and x for x in v.values())
            group='pattern' if active_pattern else 'nested' if '$ref' in tags or nested else 'fields'
            js.append({'source_url':f'https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/{DATA_REV}/Github_easy/test-00000-of-00001.parquet','source':'JSONSchemaBench','source_id':str(row['unique_id']),'schema':s,'witness':v,'stratum':group,'source_split':'Github_easy','source_revision':DATA_REV})
        except (ValueError,TypeError,KeyError,RecursionError):continue
        except Exception:continue
    complex_cases=[]
    complex_urls={name.split(' ')[0]:'https://drive.google.com/uc?export=download&id='+ident for ident,name in json.loads((a.sources/'schema-files.json').read_text())}
    for p in sorted(a.sources.glob('*schema.json')):
        try:
            s=json.loads(p.read_text());v=eligible(s)
            if len(json.dumps(v))<24 or len(json.dumps(s))<1000:continue
            complex_cases.append({'source_url':complex_urls[p.name],'source':'SchemaBench','source_id':p.name,'schema':s,'witness':v,'stratum':'complex','source_split':'Complex','source_revision':SCHEMA_REV})
        except Exception:continue
    escapes=[]
    for i,line in enumerate((a.sources/'translation_test.jsonl').open()):
        r=json.loads(line)
        try:
            s=r['model_schema'];v=eligible(r['verify_schema']);validator_for(s)(s).validate(v)
            special=[k for k,n in s.get('properties',{}).items() if 'special field' in n.get('description','') and k in s.get('required',[])]
            if not special or not any(c in r['special_token'] for c in '\\"\n\r\t'):continue
            # Ensure the special field is actually present in the validated witness.
            for key,node in s.get('properties',{}).items():
                if 'special field' in node.get('description',''):v[key]=r['special_token']
            validator_for(r['verify_schema'])(r['verify_schema']).validate(v)
            escapes.append({'source_url':'https://drive.google.com/uc?export=download&id=1XQCPZyq8SxHWuCh_pAMyeiNzdWWQJOIF','source':'SchemaBench','source_id':f'escape-{i}','schema':s,'witness':v,'verification_schema':r['verify_schema'],'special_token':r['special_token'],'stratum':'escape','source_split':'Escape Translation','source_revision':SCHEMA_REV})
        except Exception:continue
    # Deterministic candidate ranking, with an explicit bounded downloaded Complex subset.
    pools={'fields':[r for r in js if r['stratum']=='fields'],'nested':[r for r in js if r['stratum']=='nested'],'pattern':[r for r in js if r['stratum']=='pattern'],'complex':complex_cases,'escape':escapes}
    for group in pools:pools[group].sort(key=lambda r:hashlib.sha256(('0'+r['source_id']).encode()).hexdigest())
    plan=[('fields','short'),('fields','short'),('nested','medium'),('nested','long'),('pattern','medium'),('pattern','long'),('complex','long'),('escape','medium'),('fields','short'),('nested','medium'),('complex','short'),('escape','long')]
    tasks=[];seen=set()
    for group,band in plan:
        while pools[group]:
            row=pools[group].pop(0)
            if digest(row['schema']) not in seen:break
        else:raise ValueError('No candidates for '+group)
        seen.add(digest(row['schema']));schema=row['schema'];v=row['witness'];adaptation=None
        if band!='short':schema,v,adaptation=repeated(schema,v,band,tok)
        verification=row.get('verification_schema')
        if verification is not None and adaptation:
            verification,_,_=repeated(verification,row['witness'],band,tok)
            verification['minItems']=verification['maxItems']=adaptation['count']
        prompt='Generate one JSON document conforming to the following JSON Schema. Output only JSON, without Markdown fences or explanation.'
        if 'special_token' in row:prompt+=' Remember and reproduce this special token in the designated field: '+row['special_token']
        if adaptation:prompt+=f' Generate exactly {adaptation["count"]} complete records. Do not use ellipses or omit records.'
        prompt+='\n\nJSON Schema:\n'+json.dumps(schema,ensure_ascii=True)
        tid=row['source']+'-'+row['source_id']+('-array' if adaptation else '')
        tasks.append({**row,'task_id':tid,'band':band,'cohort':'core' if len(tasks)<8 else 'extension',
                      'schema':schema,'original_schema':row['schema'],'witness':v,'verification_schema':verification,'adaptation':adaptation,
                      'schema_sha256':digest(schema),'prompt':prompt,'witness_tokens':len(tok.encode(json.dumps(v,separators=(',',':')),add_special_tokens=False))})
    manifest={'version':3,'seed':0,'selection':'Pinned sources; seed-0 SHA256 source-ID ranking within strata, validated witnesses; array extensions explicitly labeled.',
              'source_limitations':['Complex candidates are the 12 SHA256-ranked files downloaded from the first 50 publicly listed files; not a uniform full-corpus sample.','Medium/long workloads are fixed-cardinality benchmark-derived extensions, reported separately.'],
              'models':[{'model':m,'model_revision':revisions[m]} for m in MODELS],'tasks':tasks,'decode_budgets':[512,2048],'policies':['fifo','h2o'],'max_new_tokens':None,
              'case_seconds_by_band':{'short':120,'medium':240,'long':420},'format_checker':False}
    (a.output/'study.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=True))
    for item in manifest['models']:
        tokenizer=AutoTokenizer.from_pretrained(item['model'],revision=item['model_revision']);rendered_tasks=[]
        for task in tasks:
            text=tokenizer.apply_chat_template([{'role':'user','content':task['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tokenizer.encode(text,add_special_tokens=False)
            rendered_tasks.append({**task,'input':text,'input_ids':ids,'prompt_tokens':len(ids),'prompt_sha256':digest(ids)})
        cohort={**manifest,**item,'tasks':rendered_tasks};cohort.pop('models')
        (a.output/(item['model'].split('/')[-1]+'.json')).write_text(json.dumps(cohort,indent=2,ensure_ascii=True))
    print(json.dumps([{'id':t['task_id'],'band':t['band'],'witness_tokens':t['witness_tokens'],'adapted':bool(t['adaptation'])} for t in tasks],indent=2))

if __name__=='__main__':main()
