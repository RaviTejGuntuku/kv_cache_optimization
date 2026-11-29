"""Local cold setup audit; each isolated worker has the task's proposed wall cap."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import time

from implementation.run_semantic_tasks import exact_json, COMPILER, RUNTIME

ROOT = Path(__file__).resolve().parents[1]
CAPS = {'benchmark-stress-12':600,'benchmark-stress-26':600,
        'B-kb_451_Normalized':300,'T06':180,'T12':180,'S10':180,
        'benchmark-control-19':180,'T01':120,'S06':120,'S07':120,
        'S11':120,'benchmark-control-04':120}


def worker(a):
    case=json.loads(a.case.read_text()); schema=case['schema']
    if a.system=='ours':
        from implementation.sequential_run import prepare_strict_source
        from implementation.aot_masks import prepare_strict
        from implementation.live_comparison import HoleMasks
        from implementation.completion_certificate import DEFAULT_POLICY
        from transformers import AutoTokenizer
        start=time.perf_counter()
        tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
        tokenizer_seconds=time.perf_counter()-start
        start=time.perf_counter()
        prepared=prepare_strict_source(schema,'Local compilation audit',case['id'])
        compiler_seconds=prepared['compile_seconds']
        row=dict(system='ours',policy=DEFAULT_POLICY,tokenizer_seconds=tokenizer_seconds,
                 schema_compile_seconds=compiler_seconds)
        if prepared['compiled']['status']!='compiled':
            status = ('preparation_failure' if prepared['compiled'].get('code') in
                      ('RESOURCE_PROFILE_UNAVAILABLE','RESOURCE_CAPACITY_UNAVAILABLE','NO_INSTANCE_WITHIN_LIMITS','EMPTY_WITHIN_GENERATION_DOMAIN')
                      else 'rejected')
            row.update(status=status,detail=prepared['compiled'])
        elif prepared.get('preparation_error'):
            row.update(status='preparation_failure',detail=prepared['preparation_error'])
        else:
            holes=HoleMasks(a.vocabulary,tokenizer,len(tokenizer))
            try:
                linked=prepare_strict(prepared['compiled'],holes,mask_mode=2,measure_mass=True)
                row.update(status='ready',mask_prepare_seconds=linked.manifest['prepare_seconds'],
                           native_domains=linked.manifest['native_domains'])
            except (ValueError,RuntimeError) as e:
                row.update(status='preparation_failure',detail=str(e))
            finally:
                holes.close()
        row['setup_seconds']=time.perf_counter()-start
    else:
        from transformers import AutoTokenizer
        from implementation.live_comparison import BaselineMask
        start=time.perf_counter()
        tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
        tokenizer_seconds=time.perf_counter()-start
        start=time.perf_counter()
        try:
            mask=BaselineMask(a.system,schema,tokenizer,len(tokenizer))
            row=dict(status='ready',warnings=mask.warnings)
        except (ValueError,RuntimeError) as e:
            row=dict(status='rejected',detail=str(e))
        row.update(system=a.system,setup_seconds=time.perf_counter()-start,
                   tokenizer_seconds=tokenizer_seconds)
    a.worker_output.write_text(exact_json(row)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--vocabulary',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--case',type=Path)
    p.add_argument('--system')
    p.add_argument('--worker-output',type=Path)
    p.add_argument('--systems', nargs='+', choices=('ours','xgrammar','llguidance'),
                   default=['ours','xgrammar','llguidance'])
    a=p.parse_args()
    if a.case:
        worker(a);return
    selection=json.loads((ROOT/'experiments/specs/sequential_mask_comparison/review_selection.json').read_text())['initial']
    tasks=[]
    for name,path in [('expanded','expanded_comparison'),('headroom','headroom44_202012')]:
        data=json.loads((ROOT/f'experiments/specs/{path}/tasks.json').read_text())
        for t in data if isinstance(data,list) else data['tasks']:
            if name+'/'+t['id'] in selection:tasks.append(t)
    tasks.sort(key=lambda t:(t['id']!='S06',CAPS[t['id']],t['id']))
    result=dict(host=platform.platform(),cpu=platform.machine(),scope='cold isolated local setup; no inference',
                policy='production strict defaults; native and syntax diagnostic masks prepared',
                vocabulary_sha256=hashlib.sha256(a.vocabulary.read_bytes()).hexdigest(),
                compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),
                runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
                versions={n:importlib.metadata.version(n) for n in ['xgrammar','llguidance','transformers']},records=[])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for i,t in enumerate(tasks):
            case=tmp/'case.json';case.write_text(exact_json(t))
            for system in a.systems:
                cap=CAPS[t['id']];out=tmp/'worker.json'
                out.unlink(missing_ok=True)
                print(f"[{i+1}/{len(tasks)}] {t['id']} {system}: cap {cap}s",flush=True)
                cmd=[sys.executable,'-m','implementation.audit_experiment1_setup','--case',str(case),
                     '--system',system,'--worker-output',str(out),'--tokenizer',str(a.tokenizer),
                     '--vocabulary',str(a.vocabulary)]
                start=time.perf_counter()
                with (tmp/'stdout').open('w') as stdout, (tmp/'stderr').open('w') as stderr:
                    process=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,start_new_session=True)
                    try:
                        process.wait(timeout=cap)
                        row=json.loads(out.read_text()) if out.exists() else dict(status='worker_error')
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL);process.wait()
                        row=dict(status='setup_cap_exceeded')
                elapsed=time.perf_counter()-start
                row.update(id=t['id'],system=system,cap_seconds=cap,worker_wall_seconds=elapsed,
                           stderr=(tmp/'stderr').read_text()[-8000:])
                result['records'].append(row)
                a.output.write_text(exact_json(result)+'\n')
                print(f"  {row['status']}: {elapsed:.2f}s wall, {row.get('setup_seconds','n/a')}s setup",flush=True)

if __name__=='__main__':main()
