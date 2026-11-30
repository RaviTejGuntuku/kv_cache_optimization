"""Compile and start every original task on CPU; no model or token linking."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
from implementation.sequential_run import prepare_strict_source
from implementation.completion_certificate import certify_artifact
from implementation.runtime_session import RuntimeSession
from implementation.run_semantic_tasks import exact_json,RUNTIME
from implementation.tests.test_finite import COMPILER


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    source=Path('experiments/specs/targeted_semantic60/tasks.json')
    tasks=json.loads(source.read_text(),parse_float=Decimal)['tasks'];rows=[]
    policy={'max_value_bytes':4096}
    manifest=dict(kind='cpu-compile-semantic-runtime-startup-not-model-evaluation',policy=policy,
        schema_transformations=False,model_calls=0,tokenizer_linking=False,compilation_timeout=None,
        source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        tasks_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),
        runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(exact_json(manifest))
    with tempfile.TemporaryDirectory() as directory:
        artifact_path=Path(directory)/'artifact.json'
        for index,task in enumerate(tasks):
            identity=task['id'];print(f'[{index+1}/60] COMPILE {identity}',flush=True)
            start=time.perf_counter();row=dict(id=identity,expected_policy_rejection=identity in ('M-eval-287','T20'))
            try:
                prepared=prepare_strict_source(task['schema'],'',identity,completion_policy=policy)
                compiled=prepared['compiled'];row['compile_seconds']=time.perf_counter()-start
                row['compilation']={k:v for k,v in compiled.items() if k!='artifact'}
                if compiled['status']!='compiled':row['status']='compiler_rejected'
                elif prepared.get('preparation_error'):
                    row['status']='certification_error';row['error']=prepared['preparation_error']
                else:
                    certified=certify_artifact(compiled['artifact'],policy)
                    artifact_path.write_text(exact_json(certified['artifact']))
                    print(f'[{index+1}/60] START {identity}',flush=True)
                    began=time.perf_counter();ready=[]
                    with RuntimeSession(artifact_path,semantic=True,on_ready=lambda:ready.append(time.perf_counter())) as runtime:
                        event=runtime.receive()
                    row['runtime_ready_seconds']=ready[0]-began
                    row['first_event_seconds']=time.perf_counter()-began
                    row['first_event']=event
                    row['status']='runtime_started' if event['status'] in ('need_input','success') else 'runtime_error'
            except Exception as error:
                row['status']='error';row['error']=dict(type=type(error).__name__,message=str(error))
            row['matches_expected']=(row['status']=='compiler_rejected' and row['compilation'].get('code')=='UNSUPPORTED_COMBINATION') if row['expected_policy_rejection'] else row['status']=='runtime_started'
            rows.append(row);(args.output/(identity+'.json')).write_text(exact_json(row))
            summary=dict(manifest=manifest,completed=len(rows),counts=dict(Counter(r['status'] for r in rows)),
                         discrepancies=[r['id'] for r in rows if not r['matches_expected']],results=rows)
            (args.output/'summary.json').write_text(exact_json(summary))
            print(f'[{index+1}/60] RESULT {identity} {row["status"]} expected={row["matches_expected"]}',flush=True)
    print(exact_json({k:v for k,v in summary.items() if k not in ('results','manifest')}),flush=True)

if __name__=='__main__':main()
