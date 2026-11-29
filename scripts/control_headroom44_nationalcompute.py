#!/usr/bin/env python3
"""Mac controller: download, pilot, verified Mac analysis, full, verified Mac analysis.

No provisioning/node lifecycle APIs. Remote phases survive disconnects in tmux;
completed raw records are copied every 30 seconds into fresh local staging trees.
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT/'.venv-structured-gen/bin/python'
SSH = ['ssh','-i',str(Path.home()/'.ssh/nc_mi355x'),'-o','IdentitiesOnly=yes',
       '-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ForwardAgent=no','ubuntu@160.211.36.75']
TRANSPORT = shlex.join(SSH[:-1])
LEASE_END = 1794528060
STOP_AT = 1794526260
IMAGE = 'headroom44-rocm:prepared'


def event(stage, **fields):
    print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**fields)),flush=True)


def remote(command):
    return subprocess.check_output([*SSH,command],text=True,timeout=45).strip()


def local(*args):
    subprocess.run([str(x) for x in args],check=True,cwd=ROOT)


def copy_outputs(run_id, staging, partial):
    command=['rsync','-az','--ignore-existing','--partial-dir=.rsync-partial','-e',TRANSPORT]
    if partial:
        command += ['--include=*/','--include=final.json','--exclude=*']
    command += [f'ubuntu@160.211.36.75:experiment/outputs/{run_id}/',str(staging)+'/']
    local(*command)


def phase(kind):
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__structured_generation_headroom_'+kind
    staging=ROOT/'experiments/results'/('.national-compute-'+run_id)
    staging.mkdir(exist_ok=False)
    env=dict(IMAGE=IMAGE,PHASE=kind,RUN_ID=run_id,LEASE_END_EPOCH=LEASE_END,WORKLOAD_STOP_AT=STOP_AT)
    launch='cd ~/experiment/src; env '+ ' '.join(shlex.quote(f'{k}={v}') for k,v in env.items())
    launch+=' bash scripts/execute_headroom44_nationalcompute.sh'
    log=f'$HOME/experiment/logs/{run_id}-session.out'
    receipt=f'$HOME/experiment/logs/{run_id}.exit'
    launch+=f' > "{log}" 2>&1; status=$?; printf "%s\\n" "$status" > "{receipt}"'
    remote('tmux new-session -d -s '+shlex.quote('headroom-'+run_id)+' '+shlex.quote(launch))
    event('phase_started',phase=kind,run_id=run_id)
    failures=0
    while True:
        try:
            status=remote(f'if test -f "{receipt}"; then cat "{receipt}"; else echo RUNNING; fi')
            if kind in ('pilot','full'):
                copy_outputs(run_id,staging,partial=True)
                n=len(list(staging.glob('worker-*/raw/*/final.json')))
                event('progress',phase=kind,run_id=run_id,completed=n)
            failures=0
        except (subprocess.SubprocessError,OSError) as error:
            failures+=1
            event('connection_or_copy_error',detail=str(error),consecutive=failures)
            if failures>=5: raise
            time.sleep(10)
            continue
        if status!='RUNNING':
            copy_outputs(run_id,staging,partial=False)
            logdir=staging/'remote_logs'
            logdir.mkdir(exist_ok=False)
            local('rsync','-az','--ignore-existing','-e',TRANSPORT,
                  f'ubuntu@160.211.36.75:experiment/logs/{run_id}/',str(logdir)+'/')
            if status!='0': raise RuntimeError(f'{kind} failed, exit={status}; retained {staging}')
            event('phase_completed',phase=kind,run_id=run_id)
            return run_id,staging
        if time.time()>LEASE_END-300:
            raise RuntimeError('Lease almost expired; partial records preserved locally, no node lifecycle action')
        time.sleep(30)


def retrieve_analyze(run_id, staging):
    workers=[staging/f'worker-{i}' for i in range(8)]
    for worker in workers:
        local(PYTHON,'benchmarking/setup/finalize_headroom_results.py',worker,'--verify')
    canonical=ROOT/'experiments/results'/run_id
    local(PYTHON,'-m','benchmarking.grammar_headroom.structured_generation_merge','--output',canonical,*workers)
    local(PYTHON,'benchmarking/setup/finalize_headroom_results.py',canonical)
    local(PYTHON,'-m','benchmarking.grammar_headroom.analyze_headroom44','--run-dir',canonical)
    event('mac_analysis_verified',run_id=run_id,path=str(canonical))
    return canonical


def approve_pilot(pilot):
    # Existing independent analyzer checked exact grid, scores and GPU event accounting.
    rows=[json.loads(p.read_text()) for p in (pilot/'raw').glob('*/final.json')]
    manifest=json.loads((pilot/'run_manifest.json').read_text())
    if len(rows)!=42 or any(r['status']=='runtime_failure' for r in rows):
        raise RuntimeError('Pilot integration gate failed')
    image_id=remote('sudo docker image inspect '+IMAGE+' --format "{{.Id}}"')
    if any(m['container_image']!=image_id for m in manifest['worker_manifests']):
        raise RuntimeError('Pilot image differs from current image')
    # Estimate the actual eight-worker mapping from model/mode mean pilot times.
    # This is a feasibility projection, not an accuracy selection or a retry.
    sys.path.insert(0,str(ROOT))
    from benchmarking.grammar_headroom.national_compute.run import load_inputs,plan,MODEL_REGISTRY
    tasks,_=load_inputs()
    task_index={t['task_id']:i for i,t in enumerate(tasks)}
    model_index={m:i for i,(m,_) in enumerate(MODEL_REGISTRY)}
    estimates=[300.]*8  # allowance for model load and service initialization
    for cell in plan(tasks,'full'):
        own=[r['timings']['T_request'] for r in rows if r['model']==cell['model'] and r['system']==cell['system']]
        i=(task_index[cell['task_id']]*4+model_index[cell['model']])%8
        estimates[i]+=statistics.mean(own)*1.25
    remaining=STOP_AT-time.time()
    event('pilot_full_projection',worker_seconds=estimates,remaining_compute_seconds=remaining,
          caveat='25% margin on pilot means plus loading; unseen long schemas can take longer')
    if max(estimates)>remaining-605:
        raise RuntimeError('Pilot projection does not fit remaining compute window; full not launched')
    approval=dict(mac_verified=True,image_id=image_id,pilot_run_id=pilot.name,
                  inventory_sha256=hashlib.sha256((pilot/'artifact_inventory.json').read_bytes()).hexdigest())
    # Create once; do not overwrite an existing receipt on either machine.
    local_approval=pilot/'analysis/nationalcompute-pilot-approved.json'
    with local_approval.open('x') as handle: json.dump(approval,handle,indent=2)
    remote('test ! -e ~/experiment/data/pilot-approved.json')
    local('rsync','-az','--ignore-existing','-e',TRANSPORT,local_approval,
          'ubuntu@160.211.36.75:experiment/data/pilot-approved.json')


def main():
    os.chdir(ROOT)
    if time.time()>=STOP_AT-1200: raise RuntimeError('Insufficient preparation time remains')
    if '--models-ready' not in sys.argv:
        phase('setup')
    run_id,staging=phase('pilot')
    pilot=retrieve_analyze(run_id,staging)
    approve_pilot(pilot)
    run_id,staging=phase('full')
    retrieve_analyze(run_id,staging)
    event('all_complete_lease_still_active',lease_end_epoch=LEASE_END)


if __name__=='__main__': main()
