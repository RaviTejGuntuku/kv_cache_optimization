"""CPU-only replay of correct wires against native masks and the saved Qwen vocabulary.
Reference answers are audit inputs only; never used for model generation.
"""
import argparse
import json
from pathlib import Path
from implementation.mask_client import MaskClient

RUN = Path('experiments/results/20261207T035427Z__prompt_comparison_tacc_full/raw')
TARGETS = [('B-generate_calendar_event_ede388c2','/event_date','2026-09-15'),
           ('M-eval-176','/loft_cohort','Brighton-Valley-2026'),
           ('M-eval-086','/foray_batch_id','FB-2026-03-12-07'),
           ('M-eval-296','',0),
           ('M-eval-219','/notes_ref','Field notes reference C12.')]

def tokenize(wire, vocab, mode):
    by_first = {}
    for i, token in enumerate(vocab):
        if token and (mode != 'byte' or len(token) == 1):
            by_first.setdefault(token[0], []).append((token,i))
    for tokens in by_first.values(): tokens.sort(key=lambda p: (-len(p[0]),p[1]))
    raw=wire.encode(); ids=[];offset=0
    while offset<len(raw):
        found=next(((token,i) for token,i in by_first.get(raw[offset],[]) if raw.startswith(token,offset)),None)
        if found is None:raise ValueError('Vocabulary cannot encode wire')
        token,i=found;ids.append(i);offset+=len(token)
    return ids

def spec_for(d):
    if 'byte_dfa' in d:return dict(kind='dfa',byte_dfa=d['byte_dfa'],max_value_bytes=d.get('domain_max_bytes',d['max_value_bytes']))
    if d['kind']=='CHOICE':return dict(kind='finite',values=[str(i) for i in range(len(d['options']))])
    s=d['schema_constraints']; result=dict(kind='string',max_value_bytes=d['max_value_bytes'])
    if s.get('minLength'): result['min_chars']=s['minLength']
    if 'maxLength' in s:result['max_chars']=s['maxLength']
    return result

def replay(client, domain, tokens, eos, budget, decision, name):
    extra={k:decision[k] for k in ['max_value_bytes','excluded_wires'] if k in decision}
    state=client.command(op='start',id=name,domain=domain,max_tokens=budget,**extra)
    for position,token in enumerate(tokens+[eos]):
        if token not in state.get('allowed',[]):
            return dict(accepted=False,blocked_at=position,token=token,status=state['status'])
        state=client.command(op='accept',id=name,token=token,position=state['position'],generation=state['generation'])
    return dict(accepted=state.get('status')=='complete',status=state['status'],accepted_wire=state.get('wire'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    vocabulary=json.loads((RUN/'vocabulary.json').read_text());vocab=[bytes(v) for v in vocabulary['vocabulary']];eos=vocabulary['eos_id']
    tasks=json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
    ref=next(t for t in tasks if t['id']=='T09')['reference']['cut_units'][0]
    targets=TARGETS+[('T09','/cut_units/0',ref)]
    records=[]
    with MaskClient(RUN/'vocabulary.json') as client:
        for n,(task,path,value) in enumerate(targets):
            raw=json.loads((RUN/'evaluations'/f'{task}__ours/result.json').read_text())
            trace=next(t for t in raw['generation']['trace'] if t['decision']['path']==path)
            d=trace['decision'];spec=spec_for(d);domain='audit'+str(n)
            response=client.command(op='compile',id=domain,spec=spec)
            if response.get('status')!='compiled':raise RuntimeError(response)
            canonical=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False)
            variants=[('correct',canonical,True)]
            if isinstance(value,str):
                variants += [('unicode_escape','"\\u%04x'%ord(value[0])+canonical[2:],True),
                             ('object_wrapper',json.dumps({path.rsplit('/',1)[-1]:value},separators=(',',':')),False)]
            if task=='M-eval-219':variants.append(('too_short','"C12"',False))
            if task=='T09':
                variants.append(('source_order',json.dumps(value,separators=(',',':')),None))
                variants.append(('whitespace',json.dumps(value,sort_keys=True),None))
            for label,wire,expected in variants:
                for mode in ['longest','byte']:
                    tokens=tokenize(wire,vocab,mode)
                    result=replay(client,domain,tokens,eos,trace['hole_token_allowance'],d,f's{len(records)}')
                    records.append(dict(task=task,path=path,variant=label,tokenization=mode,wire=wire,
                                        expected=expected,budget=trace['hole_token_allowance'],tokens=len(tokens)+1,**result))
                    print(task,label,mode,result['accepted'],flush=True)
            if task=='T09':
                tokens=tokenize(canonical,vocab,'longest')
                result=replay(client,domain,tokens,eos,1,d,'tight')
                records.append(dict(task=task,path=path,variant='insufficient_budget',tokenization='longest',expected=False,**result))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(vocabulary=str(RUN/'vocabulary.json'),
        scope='Saved local value domains; byte and greedy-longest vocabulary tokenizations, not an exhaustive tokenizer proof. Optional missing branches are not exercised.',
        records=records),indent=2)+'\n')
    failures=[r for r in records if r['expected'] is not None and r['accepted']!=r['expected']]
    print('Unexpected outcomes:',len(failures),flush=True)
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
