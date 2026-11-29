"""Select a fixed length-stratified JSONSchemaBench test cohort before generation."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import requests
import pyarrow.parquet as pq
from jsonschema.validators import validator_for
from transformers import AutoTokenizer

MODEL='Qwen/Qwen3-4B-Instruct-2507'
DATA_REV='5bd0f4640badc6f3f02df796421d21cb0ca0b141'
DEST=Path('experiments/specs/grammar_aware_compaction_headroom/cohort.json')

def walk(x):
    if isinstance(x,dict):
        yield x
        for v in x.values():yield from walk(v)
    elif isinstance(x,list):
        for v in x:yield from walk(v)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=DEST)
    ap.add_argument('--per-band',type=int,default=8)
    ap.add_argument('--continuous',action='store_true')
    args=ap.parse_args()
    rev='cdbee75f17c01a7cc42f958dc650907174af0554'
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=rev)
    bands={'short':(2048,4096),'medium':(6144,8192),'long':(12288,16384)}
    candidates={b:[] for b in bands};excluded={};seen=set()
    for split in ['Github_medium','Github_hard','Github_ultra']:
        url=f'https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/{DATA_REV}/{split}/test-00000-of-00001.parquet'
        r=requests.get(url,timeout=120);r.raise_for_status()
        print('Downloaded',split,flush=True)
        for row in pq.read_table(io.BytesIO(r.content)).to_pylist():
            try:
                schema=json.loads(row['json_schema'])
                validator=validator_for(schema);validator.check_schema(schema)
                if any(not str(node[k]).startswith('#') for node in walk(schema) for k in ['$ref','$dynamicRef'] if k in node):
                    raise ValueError('external reference')
            except Exception as e:
                key=type(e).__name__+': '+str(e).splitlines()[0][:100];excluded[key]=excluded.get(key,0)+1;continue
            digest=hashlib.sha256(row['json_schema'].encode()).hexdigest()
            if digest in seen:continue
            seen.add(digest)
            prompt='Generate one JSON document that conforms to the following JSON Schema. Output only the JSON document, with no Markdown fences or explanation.\n\nJSON Schema:\n'+row['json_schema']
            rendered=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
            ids=tokenizer.encode(rendered,add_special_tokens=False)
            for band,(lo,hi) in bands.items():
                if lo<=len(ids)<hi:
                    candidates[band].append({'task_id':str(row['unique_id']),'source_split':split,'band':band,'schema':schema,'schema_sha256':digest,
                        'input':rendered,'input_ids':ids,'prompt_tokens':len(ids),'prompt_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        'validator':validator.__name__})
    picked={band:sorted(rows,key=lambda x:x['schema_sha256'])[:args.per_band] for band,rows in candidates.items()}
    # Interleave prompt-length bands before generation.
    tasks=[picked[b][i] for i in range(args.per_band) for b in bands if i<len(picked[b])]
    output={'model':MODEL,'model_revision':rev,'dataset_revision':DATA_REV,'tasks':tasks,'candidate_counts':{k:len(v) for k,v in candidates.items()},'exclusions':excluded,
            'selection':f'SHA256 order, up to {args.per_band} per prompt-length band, before generation; GitHub splits only.',
            'context_limits':[8192,16384],'preservation_fractions':[.25,.5,.75],'capacities':[2048,4096,6144,8192,12288],
            'max_new_tokens':None if args.continuous else 2048,'case_seconds':180,'seed':17,'format_checker':False}
    args.output.write_text(json.dumps(output,indent=2))
    print(json.dumps({'selected':len(tasks),'candidates':output['candidate_counts'],'revision':rev,'lengths':[t['prompt_tokens'] for t in tasks]},indent=2))

if __name__=='__main__':main()
