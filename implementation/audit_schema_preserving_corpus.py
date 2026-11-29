"""Resumable CPU compilation audit against a frozen independent support screen.

No compilation timeout. Resource errors, policy discrepancies and UNSAT review
are distinct; the screen is not a satisfiability proof. Snapshot compiler once.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from implementation.run_semantic_tasks import COMPILER, exact_json
from implementation.completion_certificate import DEFAULT_POLICY
from implementation.headroom_replay_ours import NUMERIC_PROFILE


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def disposition(expected, result):
    status,code=result.get('status'),result.get('code')
    if code in ('RESOURCE_PROFILE_UNAVAILABLE','RESOURCE_CAPACITY_UNAVAILABLE','NO_INSTANCE_WITHIN_LIMITS','EMPTY_WITHIN_GENERATION_DOMAIN'):
        return 'execution_profile_review'
    if code=='PROCESS_FAILURE':return 'compiler_failure'
    if expected=='feature_candidate':
        if status=='compiled':return 'candidate_compiled'
        return 'unsatisfiability_review' if code=='UNSATISFIABLE_SCHEMA' else 'candidate_rejection_review'
    if expected=='outside_initial_profile':
        return 'policy_acceptance_review' if status=='compiled' else 'screen_exclusion_rejected'
    if expected in ('invalid_schema','dependency_error'):
        return 'invalid_or_dependency_acceptance_review' if status=='compiled' else 'invalid_or_dependency_rejected'
    return 'construction_certificate_review'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--limit',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--gate-tasks',type=Path,help='Compile this gate successfully before auditing the corpus')
    a=p.parse_args()
    if not 1<=a.workers<=4:p.error('Choose 1–4 CPU workers')
    tasks=[json.loads(line) for line in a.tasks.read_text().splitlines()]
    tasks.sort(key=lambda t:(len(exact_json(t['schema'])),t['benchmark'],t['id']))
    if a.limit is not None:tasks=tasks[:a.limit]
    a.output.mkdir(parents=True,exist_ok=True)
    binary=a.output/'compiler.snapshot'
    metadata_path=a.output/'metadata.json'
    profile={k:DEFAULT_POLICY[k] for k in ('max_recursive_calls','max_value_bytes','max_items','max_properties','max_key_bytes')}
    if metadata_path.exists():
        if not a.resume:p.error('Existing cohort: use --resume or choose a new output')
        metadata=json.loads(metadata_path.read_text())
        if (metadata['manifest_sha256']!=sha(a.tasks) or metadata['compiler_sha256']!=sha(binary)
                or metadata['total'] != len(tasks)):
            p.error('Snapshot/manifest changed; never mix versions')
    else:
        shutil.copy2(COMPILER,binary)
        metadata=dict(total=len(tasks),manifest=str(a.tasks.resolve()),manifest_sha256=sha(a.tasks),
                      compiler_sha256=sha(binary),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                      compilation_mode='schema_preserving',numeric_profile=NUMERIC_PROFILE,
                      execution_profile=profile,workers=a.workers,compiler_timeout=None,
                      gate_manifest_sha256=sha(a.gate_tasks) if a.gate_tasks else None,
                      note='Independent feature screen; candidate is not an UNSAT/feasibility proof. No model generation.')
        metadata_path.write_text(exact_json(metadata)+'\n')
    results_path=a.output/'results.jsonl'
    prior=[json.loads(s) for s in results_path.read_text().splitlines()] if results_path.exists() else []
    identity=lambda t:(t['benchmark'],t['id'],t['schema_sha256'])
    done={identity(t) for t in prior}
    counts=Counter(t['disposition'] for t in prior)
    active={};lock=threading.Lock();started=time.time()
    def progress(status='running'):
        with lock:
            value=dict(status=status,pid=os.getpid(),total=len(tasks),completed=sum(counts.values()),
                       counts=dict(counts),active=list(active.values()),elapsed_seconds=time.time()-started)
            tmp=a.output/'progress.tmp';tmp.write_text(exact_json(value)+'\n');tmp.replace(a.output/'progress.json')
    def run(index,t):
        folder=a.output/'cases'/str(index);folder.mkdir(parents=True,exist_ok=True)
        source=folder/'schema.json';source.write_text(exact_json(t['schema']))
        begin=time.time()
        with lock:active[index]=dict(index=index,benchmark=t['benchmark'],id=t['id'],started_at=begin)
        print(f'START {index} {t["benchmark"]} {t["id"]}',flush=True)
        raw=folder/'stdout.json';err=folder/'stderr.txt'
        process_returncode=None
        try:
            with raw.open('w') as out,err.open('w') as stderr:
                proc=subprocess.Popen([str(binary.resolve()),str(source.resolve()),'schema',
                    exact_json(metadata['numeric_profile']),exact_json(metadata['execution_profile'])],stdout=out,stderr=stderr)
                with lock:active[index]['compiler_pid']=proc.pid
                process_returncode=proc.wait()
            response=json.loads(raw.read_text())
            result={k:v for k,v in response.items() if k not in ('artifact','prompt_contract','sequential_prompt_contract')}
            if proc.returncode not in (0,1):
                result=dict(status='error',code='PROCESS_FAILURE',message=err.read_text()[-4000:])
        except (ValueError,OSError) as e:
            result=dict(status='error',code='PROCESS_FAILURE',message=str(e))
        row={k:t[k] for k in ('benchmark','id','schema_sha256')}
        expected=t.get('expected_status',t.get('status'))
        row.update(expected_status=expected,outside_reasons=t.get('outside_reasons',[]),
                   certificate_requirements=t.get('certificate_requirements',[]),
                   elapsed_seconds=time.time()-begin,process_returncode=process_returncode,compiler_result=result,
                   disposition=disposition(expected,result),case_directory=str(folder),
                   response_bytes=raw.stat().st_size if raw.exists() else 0,
                   response_sha256=sha(raw) if raw.exists() else None)
        # Plans are reproducible from frozen compiler + saved input. Keep raw
        # rejection diagnostics, but don't accumulate thousands of unused plans.
        if result.get('status')=='compiled':raw.unlink()
        with lock:active.pop(index,None)
        print(f'DONE {index} {row["disposition"]} {row["elapsed_seconds"]:.3f}s',flush=True)
        return row
    stopping=threading.Event()
    def heartbeat():
        while not stopping.wait(5):progress()
    monitor=threading.Thread(target=heartbeat,daemon=True);monitor.start()
    progress()
    if a.gate_tasks:
        if sha(a.gate_tasks) != metadata.get('gate_manifest_sha256'):
            raise ValueError('Gate manifest changed')
        gate=[json.loads(line) for line in a.gate_tasks.read_text().splitlines()]
        gate_results=[run(-1-i,t) for i,t in enumerate(gate)]
        (a.output/'gate_results.json').write_text(exact_json(gate_results)+'\n')
        if any(r['compiler_result'].get('status')!='compiled' for r in gate_results):
            stopping.set();monitor.join();progress('gate_failed')
            raise RuntimeError('Gate failed; broad audit not started')
    with results_path.open('a') as output,ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(run,i,t) for i,t in enumerate(tasks) if identity(t) not in done]
        for future in as_completed(futures):
            row=future.result();output.write(exact_json(row)+'\n');output.flush()
            with lock:counts[row['disposition']]+=1
            progress()
    stopping.set();monitor.join();progress('complete')
    print(dict(counts),flush=True)

if __name__=='__main__':main()
