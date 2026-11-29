"""Four-node Vista task shards, verified Mac pilot, bounded full batches."""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shlex
import sys

from .schema_stress_pipeline import REPO, SCRATCH, HOST, CONTROL, command, remote, log, static_checks, full_minutes, collect
from .analyze_schema_stress import verify, generation_hashes
from .schema_stress_protocol import grid

SPEC=Path('experiments/specs/20261108__schema_stress_24')


def batch_size(pilot, task_count):
    # Pilot measures all settings on one schema per model. A full task needs
    # all four models. Keep a 50% complexity allowance and 15 min setup margin.
    gpu_minutes=sum(json.loads(p.read_text())['seconds'] for p in (pilot/'raw').glob('*/final.json'))/60
    for count in range(min(24,task_count),3,-4):
        minutes=max(60,math.ceil((gpu_minutes*count/4*1.5+15)/15)*15)
        if minutes<=120:
            return count,minutes
    raise ValueError('Even a four-task batch exceeds two hours; inspect pilot before submitting more work')


def submit(phase, minutes, ledger, task_ids=None, previous=None):
    name=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__schema_stress_'+phase
    walltime=f'{minutes//60:02d}:{minutes%60:02d}:00'
    log(ledger,'allocation_scope',nodes=4,partition='gh-dev',walltime=walltime,run=name,task_ids=task_ids)
    remote(f'mkdir -p {SCRATCH}/schema-stress-logs')
    exports=f'ALL,MODE={phase},RUN_NAME={name},SCHEMA_STRESS_SPEC={SPEC}'
    # Slurm's comma-delimited export format cannot carry the task lists.
    env=['env','TASK_IDS='+','.join(task_ids or []),'PREVIOUS_RUNS='+','.join(previous or [])]
    args=['sbatch','--parsable','--account=CCR26042','--partition=gh-dev','--nodes=4',
          '--ntasks=4','--ntasks-per-node=1','--cpus-per-task=8',f'--time={walltime}',
          f'--job-name=schema-stress-{phase}',f'--output={SCRATCH}/schema-stress-logs/%x-%j.out',
          f'--error={SCRATCH}/schema-stress-logs/%x-%j.err',f'--export={exports}',
          'scripts/execute_schema_stress_parallel_vista.sh']
    result=remote(f'cd {SCRATCH}/kv_cache_research && '+shlex.join(env+args))
    job=result.splitlines()[-1].split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected Slurm job ID')
    log(ledger,'submitted',job_id=job,run=name)
    return job,name


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-dir',type=Path)
    parser.add_argument('--completed-batch-dir',action='append',type=Path,default=[],help='Verified complete raw batch; resume only unattempted tasks')
    args=parser.parse_args()
    os.chdir(REPO)
    os.environ['SCHEMA_STRESS_SPEC']=str(SPEC)
    ledger=REPO/'experiments/results'/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__schema_stress_parallel_pipeline.jsonl')
    static_checks()
    command([sys.executable,'-m','unittest','benchmarking.grammar_headroom.test_schema_stress_parallel'])
    command(['bash','-n','scripts/execute_schema_stress_parallel_vista.sh'])
    command(['ssh','-S',CONTROL,'-O','check',HOST])
    command(['bash','benchmarking/setup/sync_to_vista.sh','ravitejg'])
    for path in [SPEC/'tasks.json',Path('scripts/execute_schema_stress_parallel_vista.sh')]:
        digest=remote(f'cd {SCRATCH}/kv_cache_research && sha256sum '+shlex.quote(str(path))).split()[0]
        if digest!=hashlib.sha256((REPO/path).read_bytes()).hexdigest():
            raise RuntimeError('Remote transfer mismatch: '+str(path))
    log(ledger,'static_checks_and_sync_passed')
    if args.pilot_dir:
        pilot=args.pilot_dir.resolve()
    else:
        job,name=submit('pilot',60,ledger)
        pilot=collect(job,name,ledger)
    full_minutes(pilot)  # Validates frozen measurement hashes, complete pilot and task manifest.
    manifest=json.loads((pilot/'run_manifest.json').read_text())
    if manifest.get('platform')!='vista' or manifest.get('parallel_workers')!=4 or manifest.get('spec_root')!=str(SPEC):
        raise ValueError('Requires a four-node Vista pilot for this expanded spec')
    tasks=json.loads((REPO/SPEC/'tasks.json').read_text())
    count,minutes=batch_size(pilot,len(tasks))
    log(ledger,'full_gate_passed',pilot=pilot.name,tasks_per_batch=count,minutes_per_batch=minutes)
    previous=[];completed=set()
    for source in args.completed_batch_dir:
        source=source.resolve();verify(source)
        prior=json.loads((source/'run_manifest.json').read_text())
        fields=['platform','gpu','spec_root','task_manifest_sha256','budgets','packages',
                'structure_policy','schema_policy','compiler_options','attention_recording','attention_backend','seed']
        if prior['phase']!='full' or prior.get('parallel_workers')!=4 or any(prior.get(k)!=manifest.get(k) for k in fields) or generation_hashes(prior['code_hashes'])!=generation_hashes(manifest['code_hashes']):
            raise ValueError('Completed batch does not match the frozen pilot')
        expected=[c for c in grid(tasks,'full') if c['task']['task_id'] in prior['batch_task_ids']]
        if prior['planned_cells']!=expected:
            raise ValueError('Completed batch is missing planned model/task/configuration cells')
        if not re.fullmatch(r'\d{8}T\d{6}Z__schema_stress_full',source.name) or completed.intersection(prior['batch_task_ids']):
            raise ValueError('Invalid or overlapping completed batch')
        digest=remote(f'sha256sum {SCRATCH}/schema-stress-batches/{source.name}/artifact_inventory.json').split()[0]
        if digest!=hashlib.sha256((source/'artifact_inventory.json').read_bytes()).hexdigest():
            raise ValueError('Remote/local completed-batch inventory mismatch')
        previous.append(source.name);completed.update(prior['batch_task_ids'])
        log(ledger,'resumed_verified_batch',run=source.name,cells=len(prior['planned_cells']),job_id=prior.get('job_id'))
    remaining=[r for r in tasks if r['task_id'] not in completed]
    if not remaining:
        raise ValueError('All tasks are already complete; no GPU job needed')
    for start in range(0,len(remaining),count):
        selected=[r['task_id'] for r in remaining[start:start+count]]
        job,name=submit('full',minutes,ledger,selected,previous)
        full=collect(job,name,ledger)
        previous.append(name)
        completed.update(selected)
        expected=len(completed)*16
        report=json.loads((full/'analysis/validation.json').read_text())
        if report['planned']!=expected:
            raise RuntimeError('Cumulative batch grid size mismatch')
    log(ledger,'complete',run=full.name,cells=384,url='http://127.0.0.1:8771/?v=4#study='+full.name)


if __name__=='__main__':
    main()
