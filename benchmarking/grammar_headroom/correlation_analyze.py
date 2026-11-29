"""Verify raw RunPod artifacts on the Mac and export task-level graph data."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from jsonschema.validators import validator_for
from transformers import AutoTokenizer
from benchmarking.grammar_headroom.correlation_parser import observe


def dump(path,x):
    path.parent.mkdir(parents=True,exist_ok=True);data=json.dumps(x,separators=(',',':'),allow_nan=False).encode()
    if path.suffix=='.gz':path.write_bytes(gzip.compress(data,compresslevel=5))
    else:path.write_bytes(data)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    root=args.run_dir;out=args.output;manifest=json.loads((root/'manifest.json').read_text());cohort=manifest['cohort']
    for item in json.loads((root/'inventory.json').read_text()):
        p=root/item['path'];h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        if h.hexdigest()!=item['sha256']:raise ValueError('Checksum failed: '+str(p))
    tokenizer=AutoTokenizer.from_pretrained(cohort['model'],revision=cohort['model_revision'])
    closing_tokens=[(v,tokenizer.decode([v],skip_special_tokens=False)) for v in range(len(tokenizer))]
    closing_tokens=[(v,piece) for v,piece in closing_tokens if re.fullmatch(r'[ \t\r\n]*[}\]][ \t\r\n]*',piece)]
    tasks=[]
    for task in cohort['tasks']:
        exported={'task_id':task['task_id'],'benchmark':'JSONSchemaBench-derived / measured','schema':task['schema'],'input':task['prompt'],'model':cohort['model'],'grammar':{'productions':[
            {'id':'value','rule':'value → STRING | NUMBER | LITERAL | object | array'}, {'id':'object','rule':'object → { members? }'},
            {'id':'members','rule':'members → member (, member)*'}, {'id':'member','rule':'member → STRING : value'},
            {'id':'array','rule':'array → [ elements? ]'}, {'id':'elements','rule':'elements → value (, value)*'}]},'runs':[]}
        for f in sorted(root.glob('*/run.json')):
            raw=json.loads(f.read_text())
            if raw['task_id']!=task['task_id']:continue
            folder=f.parent;rows=[json.loads(x) for x in (folder/'steps.jsonl').read_text().splitlines()];ids=[];prefix='';token_ranges=[];seen={};steps=[];observations=[]
            for row in rows:
                if row['consumed_token_id'] is not None:
                    ids.append(row['consumed_token_id']);new=tokenizer.decode(ids,skip_special_tokens=False)
                    # Explicit overlap alignment is available only while the decoder is append-stable.
                    start=len(prefix) if new.startswith(prefix) else None
                    token_ranges.append({'position':row['position'],'start':start,'end':len(new),'step':row['step']});token=new[len(prefix):] if start is not None else ''
                    prefix=new
                else:token=''
                if row['position']!=raw['prompt_tokens']-1+row['step']:raise ValueError('Query position mismatch')
                if ids!=raw['output_ids'][:len(ids)]:raise ValueError('Consumed token alignment mismatch')
                ob=observe(prefix,task['schema']);observations.append(ob)
                for n in ob['productions']:
                    rec=seen.setdefault(n['id'],{'id':n['id'],'rule':n['rule'],'start':n['start'],'start_step':row['step']})
                    if n['complete'] and 'completed_step' not in rec:rec['completed_step']=row['step']
                current=token_ranges[-1] if token_ranges else None
                overlapping=[t for t in ob['terminals'] if current and current['start'] is not None and t['start']<current['end'] and t['end']>current['start']]
                membership=sorted(set(t['production_id'] for t in overlapping));roles=sorted(set(t['role'] for t in overlapping))
                logits=np.load(folder/f'{row["step"]:06d}.logits.npy',mmap_mode='r');z=np.asarray(logits,dtype=np.float64);z-=z.max();p=np.exp(z);p/=p.sum();positive=p>0
                probs={'entropy':float(-np.sum(p[positive]*np.log(p[positive]))),'emitted_probability':float(p[row['next_token_id']]),'closure_mass':None}
                eligible=[]
                if ob['parser']['depth'] and ob['parse_status']!='dead':
                    for v,piece in closing_tokens:
                        after=observe(prefix+piece,task['schema'])
                        if after['parse_status']!='dead' and after['parser']['depth']==ob['parser']['depth']-1:eligible.append(v)
                if eligible:
                    probs['closure_mass']=float(p[eligible].sum())
                    probs['closure_event']='syntax-legal optional-whitespace + one closing delimiter + optional-whitespace'
                maskfile=folder/f'{row["step"]:06d}.mask.npy'
                if maskfile.exists():
                    mask=np.load(maskfile).reshape(-1).astype(np.uint32);v=np.arange(len(p));allowed=((mask[v//32]>>(v%32))&1).astype(bool)
                    probs['excluded_mass']=float(p[~allowed].sum());probs['raw_top_excluded']=bool(not allowed[np.argmax(p)])
                steps.append({'step':row['step'],'position':row['position'],'token':token,'prefix':prefix,'parse_status':ob['parse_status'],'parser':ob['parser'],'schema_state':ob['schema_state'],
                              'token_annotations':{'production_id':membership[0] if len(membership)==1 else None,'production_ids':membership,'roles':roles,'depths':sorted(set(t['depth'] for t in overlapping)),'completed':{pid:next(n['complete'] for n in ob['productions'] if n['id']==pid) for pid in membership},'alignment':'append_stable' if not current or current['start'] is not None else 'unknown'},
                              'probabilities':probs,'attention':[]})
            # Compute each head's summaries from memory-mapped raw rows. Never load the whole run.
            layers=manifest['layers'];heads=manifest['heads'];head_data={(l,h):[] for l in range(layers) for h in range(heads)}
            ranges=[]
            for st,ob,row in zip(steps,observations,rows):
                if row['consumed_token_id'] is not None:ranges=token_ranges[:row['step']]
                node_by_id={n['id']:n for n in ob['productions']};groups={'live':[],'completed':[]}
                for tr in ranges:
                    if tr['start'] is None:continue
                    own=set(t['production_id'] for t in ob['terminals'] if t['start']<tr['end'] and t['end']>tr['start'])
                    if len(own)!=1 or ob['parse_status']=='dead':continue
                    n=node_by_id.get(next(iter(own)))
                    if n:groups['completed' if n['complete'] else 'live'].append(tr['position'])
                a=np.load(folder/f'{row["step"]:06d}.attention.npy',mmap_mode='r')
                if a.shape!=(layers,heads,raw['prompt_tokens']+row['step']):raise ValueError('Attention shape mismatch')
                st['pooled_weights']=np.asarray(a.mean(axis=(0,1))[raw['prompt_tokens']:],dtype=float).tolist()
                st['pooled_start']=raw['prompt_tokens']
                distance=row['position']-np.arange(a.shape[-1])
                for l in range(layers):
                    for h in range(heads):
                        w=np.asarray(a[l,h],dtype=np.float64);positive=w>0
                        rec={'step':row['step'],'layer':l,'head':h,'live_mass':float(w[groups['live']].sum()),'completed_mass':float(w[groups['completed']].sum()),
                             'live_count':len(groups['live']),'completed_count':len(groups['completed']),'entropy':float(-np.sum(w[positive]*np.log(w[positive]))),
                             'mean_distance':float(w@distance),'prompt_mass':float(w[:raw['prompt_tokens']].sum())}
                        if ob['parse_status']=='dead':
                            rec['live_mass']=None;rec['completed_mass']=None
                        # Full per-head token weights remain in raw source.
                        rec['weights']=[]  # Full token weights remain in verified raw arrays; avoid quadratic website payloads.
                        head_data[l,h].append(rec)
            for (l,h),data in head_data.items():dump(out/'heads'/f'{raw["run_id"]}-l{l}-h{h}.json.gz',data)
            status='invalid';error=None
            try:
                def unique_object(pairs):
                    result={}
                    for key,value in pairs:
                        if key in result:raise ValueError('Duplicate property: '+key)
                        result[key]=value
                    return result
                value=json.loads(raw.get('output',''),object_pairs_hook=unique_object);validator_for(task['schema'])(task['schema']).validate(value);status='pass'
            except Exception as exc:error=getattr(exc,'message',str(exc))
            if raw['finish_reason']!='eos':status='cutoff' if raw['finish_reason'] in ('deadline','context_limit','storage_limit') else raw['finish_reason']
            exported['runs'].append({'run_id':raw['run_id'],'mode':raw['mode'],'timing':'consumed-prefix-predict-next','output':raw.get('output',''),'outcome':status,'diagnostic':error,
                                     'finish_reason':raw['finish_reason'],'steps':steps,'productions':list(seen.values()),'attention_files':{'layers':layers,'heads':heads,'pattern':f'heads/{raw["run_id"]}-l{{layer}}-h{{head}}.json.gz'}})
            print('EXPORTED',raw['run_id'],len(steps),status,flush=True)
        tasks.append(exported)
    dump(out/'measured.json',{'tasks':tasks,'provenance':{'run_dir':str(root),'model':cohort['model'],'model_revision':cohort['model_revision'],'verified':True,'note':'Closure mass covers syntax-legal single-delimiter tokens with optional whitespace, not all possible closing continuations. Branch states are conservative.'}})

if __name__=='__main__':main()
