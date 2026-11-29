"""Compile every unchanged original headroom schema and join historical outcomes.

Compilation only: no model calls, rewritten schemas, dependency injection, or timeout.
"""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import subprocess
import tempfile
import time
import argparse
from benchmarking.grammar_headroom.continuation_results import records,outcome,SOURCE,FOLLOWUP

ROOT=Path(__file__).resolve().parents[1]


def digest(data):return hashlib.sha256(data).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a fresh output directory')
    manifest=ROOT/'experiments/specs/structured_generation_headroom/suite44/tasks.json'
    tasks=json.loads(manifest.read_text())
    compiler= Path(os.environ.get("SCHEMA_COMPILER", str(ROOT/'implementation/_build/default/compiler/compile.exe')))
    original,_,scored=records(str(ROOT/'experiments/results'))
    profile=dict(significant_digits=16,min_order=-12,max_order=12)
    args.output.mkdir(parents=True)
    metadata=dict(scope='Compilation only, all 44 unchanged headroom schemas',source_study=SOURCE,followup_study=FOLLOWUP,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        compiler_sha256=digest(compiler.read_bytes()),manifest_sha256=digest(manifest.read_bytes()),
        max_output_bytes=8192,numeric_profile=profile,max_recursive_calls=128,compiler_timeout=None,
        schema_rewrites=False,dependency_injection=False)
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    results=[]
    with (args.output/'results.jsonl').open('w') as output, tempfile.TemporaryDirectory() as tmp:
        for i,task in enumerate(tasks):
            schema=ROOT/task['schema_path'];raw=schema.read_bytes()
            assert digest(raw)==task['schema_sha256'],task['task_id']
            history=[dict(model=r['model'],system=r['system'],original_status=r['status'],outcome=outcome(r,scored),attempt_id=r['attempt_id'])
                     for r in original.values() if r['task_id']==task['task_id']]
            print(f"START {i+1}/{len(tasks)} {task['task_id']} {task['title']}",flush=True)
            stdout=Path(tmp)/'stdout';stderr=Path(tmp)/'stderr';start=time.perf_counter()
            with stdout.open('w') as out,stderr.open('w') as err:
                p=subprocess.run([str(compiler),str(schema),'8192',json.dumps(profile)],stdout=out,stderr=err)
            elapsed=time.perf_counter()-start;response=stdout.read_bytes()
            try:
                result=json.loads(response)
                assert result.get('status') in ['compiled','error']
                result={k:v for k,v in result.items() if k!='artifact'}
            except (ValueError,AssertionError,AttributeError):
                result=dict(status='error',code='PROCESS_FAILURE',message=stderr.read_text()[:2000])
            if p.returncode not in [0,1]:result=dict(status='error',code='PROCESS_FAILURE',message=stderr.read_text()[:2000])
            row=dict(id=task['task_id'],title=task['title'],schema_path=task['schema_path'],schema_sha256=task['schema_sha256'],
                dialect=task.get('schema_dialect',json.loads(raw).get('$schema','undeclared; compiler defaults apply')),historical_outcomes=history,
                constrained_failure=any(r['system'] in ['xgrammar','llguidance'] and r['outcome']!='valid' for r in history),
                compiler_result=result,elapsed_seconds=elapsed,returncode=p.returncode,
                response_sha256=digest(response),response_bytes=len(response))
            results.append(row);output.write(json.dumps(row)+'\n');output.flush()
            print(f"DONE {i+1}/{len(tasks)} {result['status']} {result.get('code','')} {elapsed:.2f}s",flush=True)
    counts=lambda rows:dict(Counter('compiled' if r['compiler_result']['status']=='compiled' else r['compiler_result']['code'] for r in rows))
    summary=dict(all_schemas=counts(results),historical_constrained_failure_schemas=counts([r for r in results if r['constrained_failure']]),
        failure_subset_size=sum(r['constrained_failure'] for r in results),total=len(results))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
