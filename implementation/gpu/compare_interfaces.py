"""Serial prompt-interface ablation against an already loaded loopback hole server.

Run on the GPU host so raw model responses stay there until explicitly synced.
No reference answer is passed to the provider. This is a development experiment,
not a serving-throughput benchmark.
"""
import argparse
import hashlib
from pathlib import Path
import time
import requests
from implementation.live_pilot import execute
from implementation.model_prompt import render_prefix, render_concise, render_compact, render_conformance
from implementation.run_semantic_tasks import ROOT, COMPILER, RUNTIME, exact_json, parse_json
from implementation.semantic_scoring import score


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8780')
    parser.add_argument('--tasks',nargs='+',required=True)
    parser.add_argument('--styles',nargs='+',choices=['prefix','concise','compact'],default=['prefix','concise','compact'])
    parser.add_argument('--max-tokens',type=int,default=2048)
    parser.add_argument('--conformance-only',action='store_true')
    parser.add_argument('--reasoning',action='store_true')
    parser.add_argument('--group-records',action='store_true',help='Experimental syntax-masked record proposal with validation and native replay')
    parser.add_argument('--numeric-profile',type=parse_json,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.conformance_only:args.styles=["conformance"]
    manifest_path=ROOT/'docs/benchmark_contract_tasks/tasks.json'
    manifest=parse_json(manifest_path.read_text())
    backend=requests.get(args.url+'/',timeout=10);backend.raise_for_status()
    if args.conformance_only and 'conformance_only' not in backend.json().get('supported_completion_policies',[]):
        raise RuntimeError('BACKEND_DOES_NOT_SUPPORT_CONFORMANCE_POLICY')
    report=dict(completion_policy='conformance_only' if args.conformance_only else 'source_grounded',mode='serial_hole_interface_ablation',model_backend=backend.json(),reasoning=args.reasoning,
                max_generated_tokens=args.max_tokens,numeric_profile=args.numeric_profile,retries=0,group_records=args.group_records,
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),
                runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
                prompt_source_sha256=hashlib.sha256((ROOT/'implementation/model_prompt.py').read_bytes()).hexdigest(),results=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    renderers=dict(prefix=render_prefix,concise=render_concise,compact=render_compact,conformance=render_conformance)
    for task in manifest['tasks']:
        if task['id'] not in args.tasks:continue
        for style in args.styles:
            remaining=args.max_tokens
            print('START',task['id'],style,flush=True)
            def provider(packet,decision):
                nonlocal remaining
                if remaining<1:raise RuntimeError('DOCUMENT_TOKEN_LIMIT_EXCEEDED')
                print('HOLE',task['id'],style,decision['path'],decision['kind'],remaining,flush=True)
                prompt=renderers[style](packet)
                response=requests.post(args.url+'/answer',headers={'Content-Type':'application/json'},data=exact_json(dict(prompt=prompt,decision=decision,
                    max_tokens=min(2048 if args.reasoning else 256,remaining),reasoning=args.reasoning,masked=True,conformance_only=args.conformance_only)).encode(),timeout=600)
                response.raise_for_status();answer=response.json()
                remaining-=answer.get('metadata',{}).get('output_tokens',0)
                if 'error' in answer:
                    from implementation.live_comparison import GenerationFailure
                    failure=GenerationFailure(answer['error'],answer.get('metadata',{}),answer.get('partial_wire',''))
                    failure.prompt=prompt
                    raise failure
                return dict(answer,prompt=prompt)
            started=time.perf_counter()
            case=dict(id=task['id'],schema=task['schema'],task=task['input']['prompt_or_description'],
                      source='',max_output_bytes=8192,numeric_profile=args.numeric_profile)
            if args.group_records:
                from implementation.grouped_filler import GroupedRecords
                filler=GroupedRecords(provider)
            else:filler=provider
            result=execute(case,filler)
            if args.group_records:result=filler.finish(result)
            row=dict(id=task['id'],prompt_style=style,schema_sha256=task['schema_sha256'],
                     generated_tokens=args.max_tokens-remaining,seconds=time.perf_counter()-started,
                     semantic_score=score(task,result['result']),**result)
            report['results'].append(row)
            args.output.write_text(exact_json(report)+'\n')
            print('DONE',task['id'],style,row['result']['status'],row['semantic_score'],flush=True)


if __name__=='__main__':main()
