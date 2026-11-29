"""Exercise the same HTTP handoffs as the workbench buttons, without retries."""
import argparse
import json
from pathlib import Path
import time
import requests
from implementation.schema_validation import validator_for
from implementation.tests.check_contract_tasks import MANIFEST,verify
from implementation.run_semantic_tasks import parse_final,exact_json
from implementation.semantic_scoring import score


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--url',default='http://127.0.0.1:8772')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--tasks',nargs='+',default=['T01','T07'])
    parser.add_argument('--reasoning',action='store_true');args=parser.parse_args()
    manifest=json.loads(MANIFEST.read_text());verify(manifest)
    cases=[dict(id=t['id'],schema=t['schema'],task=t['input']['prompt_or_description'],original=t) for t in manifest['tasks'] if t['id'] in args.tasks]
    cases.append(dict(id='authored-unique-matching',schema={'type':'array','items':{'enum':['red','green','blue']},
        'uniqueItems':True,'minItems':2,'maxItems':2,'contains':{'enum':['red','green']},'minContains':1,'maxContains':2},
        task='Return the colors green followed by blue. Preserve that order, without substitutions or repetitions.'))
    report=dict(mode='live_workbench_http',reasoning=args.reasoning,max_model_tokens=8192,retries=0,results=[])
    def post(endpoint,data):
        response=requests.post(args.url+endpoint,json=data,timeout=240);response.raise_for_status();return parse_final(response.text)
    for case in cases:
        started=time.perf_counter();print('START',case['id'],flush=True)
        state=post('/api/compile',dict(schema=case['schema'],task=case['task'],max_model_tokens=8192));trace=[]
        while state['result']['status']=='need_input':
            if len(trace)>=128:raise RuntimeError('HOLE_LIMIT_EXCEEDED')
            print("HOLE",case["id"],state["packet"]["target"],state["packet"]["breakpoint"],state.get("remaining_model_tokens"),flush=True)
            before=state
            state=post('/api/model',dict(session_id=state['session_id'],revision=state['revision'],reasoning=args.reasoning,masked=True))
            trace.append(dict(packet=before['packet'],prompt=before['prompt'],answer=state.get('model_answer'),remaining_model_tokens=state.get('remaining_model_tokens')))
        result=state['result'];row=dict(id=case['id'],result=result,trace=trace,seconds=time.perf_counter()-started,
            schema_valid=validator_for(case['schema']).is_valid(result['value']) if result['status']=='success' else None)
        row['semantic']=score(case['original'],result) if 'original' in case else dict(passed=result.get('value')==['green','blue'],rubric='authored example, not an original benchmark task')
        report['results'].append(row);args.output.write_text(exact_json(report)+'\n')
        print('DONE',case['id'],result['status'],row['semantic'],flush=True)

if __name__=='__main__':main()
