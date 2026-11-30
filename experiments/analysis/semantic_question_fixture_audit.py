"""CPU fixtures for real task question chains; NOT a model accuracy experiment.

Reference values steer answers only. Prompt construction receives a new case with
schema/task/source and no reference field. No GPU, learned calls, or retries.
"""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from implementation.sequential_run import prepare_strict_source
from implementation.completion_certificate import certify_artifact
from implementation.runtime_session import RuntimeSession
from implementation.run_semantic_tasks import exact_json,RUNTIME
from implementation.probe_generation import lookup,MISSING,steer,canonical_wire,numeric_probe_wire,equal
from implementation.semantic_question_lowering import OptionRegistry,lower_decision
from implementation.semantic_question_prompt import build_context,render_question
from implementation.schema_validation import validator_for

TASKS=Path('experiments/specs/targeted_semantic60/tasks.json')
IDENTITIES=('M-eval-052','M-eval-262','M-eval-219')

def fixture(task):
    policy={'max_value_bytes':4096}
    prepared=prepare_strict_source(task['schema'],task['input'],task['id'],completion_policy=policy)
    if prepared['compiled']['status']!='compiled':raise AssertionError(prepared['compiled'])
    artifact=certify_artifact(prepared['compiled']['artifact'],policy)['artifact']
    case={**prepared['case'],'source':''}
    assert 'reference' not in case
    context=build_context(case['task'],case['source'],case['schema'])
    registry=OptionRegistry();trace=[]
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'plan.json';path.write_text(exact_json(artifact))
        with RuntimeSession(path,semantic=True) as runtime:
            while True:
                request=runtime.receive()
                if request['status']!='need_input':result=request;break
                lowered=lower_decision(case,request,registry)
                question=render_question(lowered.question)
                if request.get('local_frontier'):
                    target=lookup(task['reference'],request['path'])
                    answer=exact_json({'missing':True}) if target is MISSING else exact_json(target)
                else:
                    target=steer(task['reference'],request)
                    wire=numeric_probe_wire(target,request) if request.get('response_codec')=='json_number_text' else canonical_wire(target) if 'excluded_wires' in request else exact_json(target)
                    answer=wire if request.get('response_codec') in ('json_number_text','json_object_text','json_value_text') else target
                trace.append(dict(request=request,rendered_question=question,fixture_answer=answer,
                                  fixture_only=True,lowering=lowered.metadata))
                runtime.send(answer)
    if result['status']!='success':raise AssertionError((task['id'],result,trace[-1:]))
    assert equal(result['value'],task['reference']),(task['id'],result)
    assert validator_for(task['schema']).is_valid(result['value'])
    targeted={
        'M-eval-052':('/speleothem_density_per_km','OPTIONAL_VALUE'),
        'M-eval-262':('/mitigation_actions','LIST_VALUE'),
        'M-eval-219':('/dating_methods','LIST_VALUE'),
    }
    path,kind=targeted[task['id']]
    relevant=[entry for entry in trace if entry['request']['path']==path or entry['request']['path'].startswith(path+'/')]
    assert len(relevant)==1 and relevant[0]['request']['kind']==kind,(task['id'],[(e['request']['path'],e['request']['kind']) for e in relevant])
    return dict(id=task['id'],kind='cpu-reference-steering-not-model-evaluation',source_schema_unchanged=True,
                context=context,trace=trace,result=result,schema_valid=True,reference_reachable=True,
                kinds=dict(Counter(e['request']['kind'] for e in trace)),targeted_request=relevant[0])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    tasks={t['id']:t for t in json.loads(TASKS.read_text(),parse_float=Decimal)['tasks']}
    summaries=[]
    for identity in IDENTITIES:
        result=fixture(tasks[identity]);(args.output/(identity+'.json')).write_text(exact_json(result))
        summary={k:result[k] for k in ('id','schema_valid','reference_reachable','kinds')}
        summaries.append(summary);print(exact_json(summary),flush=True)
    manifest=dict(kind='cpu-reference-steering-not-model-evaluation',retries=0,
                  source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
                  tasks_sha256=hashlib.sha256(TASKS.read_bytes()).hexdigest(),tasks=summaries)
    (args.output/'summary.json').write_text(exact_json(manifest))

if __name__=='__main__':main()
