"""Freeze source-backed follow-up tasks before observing model outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from jsonschema.validators import validator_for
from benchmarking.grammar_headroom.journal import atomic_json
from benchmarking.grammar_headroom.prepare_study import DATA_REV


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def rank(row):
    return digest(['schema-followup-seed-0',row['task_id']])


def check(schema):
    validator_for(schema).check_schema(schema)
    if len(json.dumps(schema))>24000:
        raise ValueError('schema exceeds frozen 24K-character prompt bound')
    def visit(node):
        if isinstance(node,dict):
            for key,value in node.items():
                if key in ('$ref','$dynamicRef') and not str(value).startswith('#'):
                    raise ValueError('external reference requires unresolved resource')
                visit(value)
        elif isinstance(node,list):
            for value in node:visit(value)
    visit(schema)


def convert_bfcl(schema):
    # Parameter types in Python BFCL are not JSON Schema type names.
    out=dict(schema)
    kind=out.get('type')
    mapping={'dict':'object','float':'number','tuple':'array'}
    if kind=='any':out.pop('type')
    elif kind in mapping:out['type']=mapping[kind]
    if 'properties' in out:out['properties']={k:convert_bfcl(v) for k,v in out['properties'].items()}
    if 'items' in out:out['items']=convert_bfcl(out['items'])
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True)
    ap.add_argument('--bfcl',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();sources=a.sources;sources.mkdir(parents=True,exist_ok=True)
    seen=set();rejections=[];tasks=[]
    def select(rows,n):
        selected=[]
        for row in sorted(rows,key=rank):
            try:check(row['schema'])
            except Exception as e:
                rejections.append({'task_id':row['task_id'],'reason':str(e)[:300]});continue
            key=digest(row['schema'])
            if key in seen:continue
            seen.add(key);selected.append(row)
            if len(selected)==n:break
        if len(selected)!=n:raise ValueError(f'Insufficient eligible source tasks: {len(selected)}/{n}')
        return selected
    # Explicit source strata, not sampled according to model success.
    for split in ['Github_easy','Github_medium','Github_hard','Glaiveai2K','JsonSchemaStore']:
        file=hf_hub_download('epfl-dlab/JSONSchemaBench',f'{split}/test-00000-of-00001.parquet',repo_type='dataset',revision=DATA_REV)
        rows=[]
        for index,row in enumerate(pq.read_table(file).to_pylist()):
            schema=row['json_schema'];schema=json.loads(schema) if isinstance(schema,str) else schema
            rows.append(dict(task_id=f'jsb-{split}-{row.get("unique_id",index)}',benchmark='JSONSchemaBench',
                             source_revision=DATA_REV,stratum=split,schema=schema))
        tasks+=select(rows,20)
    files=json.loads((sources/'schemabench-source-files.json').read_text())
    def fetch(pair):
        ident,name=pair;path=sources/name
        if not path.exists():
            r=requests.get('https://drive.google.com/uc',params={'export':'download','id':ident},timeout=60)
            r.raise_for_status();json.loads(r.content);path.write_bytes(r.content)
        return dict(task_id='sb-complex-'+name,benchmark='SchemaBench',stratum='complex',
                    source_url='https://drive.google.com/uc?export=download&id='+ident,
                    source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),schema=json.loads(path.read_text()))
    with ThreadPoolExecutor(max_workers=8) as executor:
        complex_rows=list(executor.map(fetch,files))
    tasks+=select(complex_rows,40)
    escapes=[]
    for index,line in enumerate((sources/'translation_test.jsonl').open()):
        row=json.loads(line)
        escapes.append(dict(task_id=f'sb-escape-{index}',benchmark='SchemaBench',stratum='escape',
            schema=row['model_schema'],verification_schema=row['verify_schema'],special_token=row['special_token'],
            source_sha256=hashlib.sha256(line.encode()).hexdigest()))
    tasks+=select(escapes,60)
    import subprocess
    bfcl_revision=subprocess.check_output(['git','-C',str(a.bfcl),'rev-parse','HEAD'],text=True).strip()
    data=a.bfcl/'berkeley-function-call-leaderboard/bfcl_eval/data'
    for category in ['simple_python','multiple','parallel','parallel_multiple']:
        rows=[json.loads(line) for line in (data/f'BFCL_v4_{category}.json').open()]
        answers={r['id']:r for r in map(json.loads,(data/'possible_answer'/f'BFCL_v4_{category}.json').open())}
        candidates=[]
        for row in rows:
            alternatives=[]
            for fn in row['function']:
                alternatives.append({'type':'object','properties':{'name':{'const':fn['name']},
                    'arguments':convert_bfcl(fn['parameters'])},'required':['name','arguments'],'additionalProperties':False})
            schema={'type':'array','items':{'anyOf':alternatives},'minItems':1}
            if 'parallel' not in category:schema['maxItems']=1
            candidates.append(dict(task_id='bfcl-'+row['id'],benchmark='BFCL',stratum=category,
                schema=schema,source_revision=bfcl_revision,original=row,answer=answers[row['id']]))
        tasks+=select(candidates,50)
    for task in tasks:
        prefix='Generate one JSON document conforming to the following JSON Schema. Output only JSON, without Markdown fences or explanation.'
        if task['benchmark']=='BFCL':
            prefix='Select the correct function calls and arguments to answer the user request. Output a JSON array of calls, each containing name and arguments.\nRequest:\n'+json.dumps(task['original']['question'])+'\nAvailable functions:\n'+json.dumps(task['original']['function'])
        if 'special_token' in task:prefix+='\nReproduce this special token in the designated field: '+task['special_token']
        task['prompt']=prefix+'\nJSON Schema:\n'+json.dumps(task['schema'],ensure_ascii=True)
    atomic_json(a.output,dict(seed=0,tasks=tasks,rejections=rejections,
        adaptation='BFCL Python parameter types mapped to JSON types; calls serialized as array of name/arguments objects',
        source_notes='SchemaBench Complex selection currently limited to explicitly listed Drive files; source hashes retained.'))
    print('FROZEN',len(tasks),a.output)


if __name__=='__main__':main()
