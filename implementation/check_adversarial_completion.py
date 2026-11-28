"""Controlled token-preference experiment, NOT learned-model accuracy.

Use the same token preference order for native count holes and whole-document
baselines. A preference for another array item over closure exercises the
absence/presence of budget-aware completion. Never call this nontermination:
all experiments have a finite hard cap and report incomplete output at that cap.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile
import torch
from transformers import AutoTokenizer
from implementation.live_comparison import BaselineMask
from implementation.mask_client import MaskClient
from implementation.run_semantic_tasks import COMPILER,RUNTIME,invoke,parse_final,exact_json


def run(directory,output):
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    vocabulary=directory/'bytes.json';eos=tokenizer.eos_token_id;size=len(tokenizer)
    preference=list('9876543210["a,]')
    priorities={eos:1}
    for rank,char in enumerate(preference):
        ids=tokenizer.encode(char,add_special_tokens=False)
        if len(ids)!=1:raise ValueError('Preference character is not a single token')
        priorities[ids[0]]=100-rank
    logits=torch.full((1,size),-1000.)
    for token,priority in priorities.items():logits[0,token]=priority
    budget=8;byte_limit=32
    schema=dict(type='array',items={'const':'a'},minItems=1)
    result=dict(mode='controlled_adversarial_token_preferences',model_inference=False,
        schema=schema,max_generated_tokens=budget,max_output_bytes=byte_limit,
        tokenizer_sha256=hashlib.sha256((directory/'tokenizer.json').read_bytes()).hexdigest(),
        compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
        preference=preference+['EOS'],versions={p:importlib.metadata.version(p) for p in ['xgrammar','llguidance']},systems={})
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);source=root/'schema';source.write_text(json.dumps(schema))
        compiled=invoke(COMPILER,source,byte_limit);artifact=root/'artifact';artifact.write_text(exact_json(compiled['artifact']))
        answers=root/'answers';answers.write_text('[]');decision=invoke(RUNTIME,artifact,answers)
        with MaskClient(vocabulary) as client:
            response=client.command(op='compile',id='count',spec=dict(kind='count',min_count=decision['min_count'],max_count=decision['max_count']))
            if response['status']!='compiled':raise RuntimeError(response)
            state=client.command(op='start',id='s',domain='count',max_tokens=budget)
            tokens=[]
            while state['status']=='pending':
                token=max(state['allowed'],key=lambda i:(priorities.get(i,-1000),-i));tokens.append(token)
                state=client.command(op='accept',id='s',token=token,position=state['position'],generation=state['generation'])
            if state['status']!='complete':raise RuntimeError(state)
            answers.write_text(json.dumps([parse_final(state['wire'])]));generated=invoke(RUNTIME,artifact,answers)
            if generated['status']!='success':raise RuntimeError(generated)
            result['systems']['ours']=dict(status='success',generated_tokens=len(tokens),hole_wire=state['wire'],result=generated)
        for engine in ['xgrammar','xgrammar_any_order','llguidance']:
            mask=BaselineMask(engine,schema,tokenizer,size);tokens=[];complete=False
            for _ in range(budget):
                scores=mask(logits.clone(),tokens)
                if not torch.isfinite(scores).any():raise RuntimeError('EMPTY_MASK')
                token=int(scores.argmax());tokens.append(token)
                if token==eos:complete=True;break
            wire=tokenizer.decode([t for t in tokens if t!=eos],skip_special_tokens=False)
            result['systems'][engine]=dict(status='eos' if complete else 'incomplete_at_token_limit',generated_tokens=len(tokens),wire=wire)
    output.write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.tokenizer,a.output)['systems'],indent=2))
