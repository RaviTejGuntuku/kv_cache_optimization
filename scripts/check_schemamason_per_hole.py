"""CPU-only coverage audit with pinned tokenizers; never loads model weights."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from implementation.prepared_schema import PreparedSchema
from implementation.context_admission import ContextAdmissionError
from implementation.prompt_template_bundle import load_template_bundle
from implementation.prompt_model_catalog import PINS
from implementation.experiment1_gpu import instruction


def hole_limits(schema):
    """Explicit token profile: 128 scalar, 32 numeric, 512 collection/default.

    Merge alternative declarations by maximum. References and dynamic paths keep
    the default rather than guessing a source projection. EOS is included.
    """
    limits={}
    def visit(node,path):
        if not isinstance(node,dict):return
        typ=node.get('type')
        cap=32 if typ in ('number','integer') else 128 if typ in ('string','boolean','null') or 'enum' in node else 512
        limits[path]=max(limits.get(path,0),cap)
        for name,child in node.get('properties',{}).items():
            visit(child,path+'/'+name.replace('~','~0').replace('/','~1'))
        if typ=='array' or 'items' in node or 'prefixItems' in node:
            maximum=node.get('maxItems',max(node.get('minItems',0),16))
            if type(maximum) is int and 0<=maximum<=64:
                prefix=node.get('prefixItems',[])
                for index in range(maximum):
                    visit(prefix[index] if index<len(prefix) else node.get('items'),path+'/'+str(index))
        for key in ['allOf','anyOf','oneOf']:
            for child in node.get(key,[]):visit(child,path)
        for key in ['if','then','else']:visit(node.get(key),path)
    visit(schema,'')
    return {path:cap for path,cap in limits.items() if cap<512}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['qwen8b','qwen4b'],required=True);parser.add_argument('--tasks',nargs='*');parser.add_argument('--output',type=Path);args=parser.parse_args()
    root=(args.output or Path('experiments/results/schemamason-per-hole-20261209/cpu'))/args.model;root.mkdir(parents=True,exist_ok=True)
    model='Qwen/Qwen3-'+('8B' if args.model=='qwen8b' else '4B')
    tok=AutoTokenizer.from_pretrained(model,revision=PINS[model],local_files_only=True)
    vocab=Path('experiments/results/schemamason-preparation-fix-20261209/raw')/args.model/'full/vocabulary.json'
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    torch.set_num_threads(1)
    for task in tasks:
        if args.tasks and task['id'] not in args.tasks:continue
        dest=root/(task['id']+'.json')
        if dest.exists():continue
        start=time.monotonic();limits=hole_limits(task['schema']);print('START',args.model,task['id'],flush=True)
        row=dict(id=task['id'],model=model,revision=PINS[model],max_hole_tokens=512,hole_token_limits=limits,context_limit=40960,headroom_tokens=8)
        try:
            with PreparedSchema.prepare(task['schema'],vocab,tok,151936,max_hole_tokens=512,
                    hole_token_limits=limits,context_headroom_tokens=8,measure_mass=False) as handle:
                try:
                    row['certificate']=handle.preflight_context(instruction(task),context_limit=40960,mode='preserve',model_id=model,template_bundle=bundle)
                    row['status']='admitted'
                except ContextAdmissionError as error:
                    row.update(status='context_rejection',certificate=error.certificate)
        except Exception as error:
            row.update(status='preparation_rejection' if isinstance(error,ValueError) else 'error',error=str(error),error_type=type(error).__name__)
        row['seconds']=time.monotonic()-start
        dest.write_text(json.dumps(row,indent=2)+'\n')
        print('RESULT',args.model,task['id'],row['status'],row.get('certificate',{}).get('required_context_tokens'),round(row['seconds'],2),flush=True)

if __name__=='__main__':main()
