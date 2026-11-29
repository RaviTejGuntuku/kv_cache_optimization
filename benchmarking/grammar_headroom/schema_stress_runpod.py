"""Run an already-approved, guarded RunPod session through pilot and full study."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import time

from .schema_stress_pipeline import command, ensure_viewer, full_minutes, log, static_checks, REPO
from .analyze_schema_stress import analyze


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env',type=Path,default=Path.home()/'.runpod_idle_guard/kv_cache.env')
    parser.add_argument('--deadline',type=int,required=True,help='Absolute end of the user-approved billed session')
    parser.add_argument('--pilot-only',action='store_true',help='Publish verified pilot; leave full stage for local review')
    parser.add_argument('--pilot-dir',type=Path,help='Resume full stage from this verified same-pod pilot')
    parser.add_argument('--spec-root',type=Path,default=Path('experiments/specs/20261108__benchmark_schema_stress'))
    args=parser.parse_args()
    os.chdir(REPO)
    spec=args.spec_root.resolve().relative_to(REPO)
    if not str(spec).startswith('experiments/specs/') or not (REPO/spec/'tasks.json').is_file():
        parser.error('Use an existing experiment spec directory under experiments/specs')
    os.environ['SCHEMA_STRESS_SPEC']=str(spec)
    guard=['bash','scripts/runpod_idle_guard.sh','--env',str(args.env)]
    static_checks()
    command(['bash','-n','scripts/execute_schema_stress_on_runpod.sh'])
    resolved=command(guard+['--resolve-ssh'])
    endpoint=dict(line.split('=',1) for line in resolved.splitlines() if '=' in line)
    key=command(['bash','-c','source "$1"; printf "%s" "$RUNPOD_SSH_KEY"','_',str(args.env)])
    ssh=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new','-i',key,
         '-p',endpoint['RUNPOD_SSH_PORT'],'root@'+endpoint['RUNPOD_SSH_HOST']]
    transport=shlex.join(ssh[:-1])
    target=ssh[-1]
    def remote(text):
        return command(ssh+[text])
    command(guard+['--dry-run'])
    command(guard+['--sync-up'])
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    ledger=REPO/'experiments/results'/f'{stamp}__schema_stress_runpod_pipeline.jsonl'
    log(ledger,'approved_session',pod_id=endpoint['RUNPOD_POD_ID'],
        hourly_price=endpoint.get('RUNPOD_POD_COST_PER_HR'),deadline=args.deadline,guard_enabled=True)
    remote('mkdir -p /workspace/schema-stress-logs /workspace/headroom_results')
    if args.pilot_only and args.pilot_dir:
        parser.error('--pilot-only and --pilot-dir are mutually exclusive')
    pilot=args.pilot_dir.resolve() if args.pilot_dir else None
    phases=['full'] if pilot else ['pilot'] if args.pilot_only else ['pilot','full']
    for phase in phases:
        if phase=='full':
            estimate=full_minutes(pilot)
            previous=json.loads((pilot/'run_manifest.json').read_text())
            if previous.get('spec_root','experiments/specs/20261108__benchmark_schema_stress')!=str(spec):
                raise RuntimeError('Full stage must select the same spec as its pilot')
            if previous.get('platform')!='runpod' or previous.get('pod_id')!=endpoint['RUNPOD_POD_ID']:
                raise RuntimeError('Full stage requires a verified pilot from this same RunPod session')
            remaining=(args.deadline-time.time())/60
            if estimate>remaining:
                raise RuntimeError(f'Full estimate {estimate} minutes exceeds approved session time remaining {remaining:.0f}; do not extend billing automatically')
            log(ledger,'full_gate_passed',pilot=pilot.name,estimated_full_minutes=estimate)
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        name=f'{stamp}__schema_stress_{phase}'
        invocation=shlex.join(['env','MODE='+phase,'RUN_NAME='+name,
                              'SCHEMA_STRESS_SPEC='+str(spec),
                              'RUNPOD_POD_ID='+endpoint['RUNPOD_POD_ID'],
                              'SESSION_DEADLINE='+str(args.deadline),
                              'bash','scripts/execute_schema_stress_on_runpod.sh'])
        wrapped=invocation+'; result=$?; printf "%s\\n" "$result" > /workspace/schema-stress-logs/'+name+'.exit; exit "$result"'
        launch=('cd /root/kv_cache_research || exit 1; nohup bash -c '+shlex.quote(wrapped)+
                f' > /workspace/schema-stress-logs/{name}.out 2> /workspace/schema-stress-logs/{name}.err < /dev/null & echo $!')
        pid=remote(launch).splitlines()[-1]
        if not pid.isdigit():
            raise RuntimeError('Unexpected launcher PID')
        log(ledger,'started',phase=phase,pid=pid,run=name)
        source='/workspace/headroom_results/'+name
        while True:
            state=remote(f'if test -f /workspace/schema-stress-logs/{name}.exit; then if test -f {source}/artifact_inventory.json; then echo DONE; else echo FAILED; fi; elif kill -0 {pid} 2>/dev/null; then echo RUNNING; else echo FAILED; fi')
            tail=remote(f'tail -n 2 /workspace/schema-stress-logs/{name}.out')
            log(ledger,'progress',phase=phase,state=state,tail=tail)
            if state=='DONE':
                break
            if state!='RUNNING':
                diagnostics=remote(f'tail -n 50 /workspace/schema-stress-logs/{name}.out /workspace/schema-stress-logs/{name}.err')
                log(ledger,'failed',diagnostics=diagnostics)
                raise RuntimeError('Remote launcher failed; preserve pod, inspect diagnostics, and keep lifecycle guard active')
            if time.time()>args.deadline:
                raise RuntimeError('Approved session deadline reached; lifecycle guard stops billing')
            time.sleep(30)
        local=REPO/'experiments/results'/name
        if local.exists():
            raise RuntimeError('Refusing to merge result directories')
        command(['rsync','-a','-e',transport,target+':'+source,str(REPO/'experiments/results')+'/'])
        exit_code=remote(f'cat /workspace/schema-stress-logs/{name}.exit')
        if exit_code!='0':
            raise RuntimeError('RunPod launcher failed; raw artifacts pulled and preserved; analysis/full run blocked')
        report=analyze(local)
        log(ledger,'verified_analyzed_on_mac',run=name,validation=report)
        ensure_viewer()
        from urllib.request import urlopen
        with urlopen('http://127.0.0.1:8771/latest.json',timeout=30) as response:
            catalog=json.load(response)
        if not any(study['id']==name for study in catalog['studies']):
            raise RuntimeError('Website registration failed')
        log(ledger,'website_registered',run=name,url='http://127.0.0.1:8771/?v=2#study='+name)
        if phase=='pilot':
            pilot=local
    if args.pilot_only:
        log(ledger,'pilot_ready_for_review',pilot=str(pilot),deadline=args.deadline,guard_enabled=True)
        return
    command(guard+['--dry-run'])
    command(guard+['--stop'])
    log(ledger,'complete_pod_stopped',pod_id=endpoint['RUNPOD_POD_ID'])


if __name__=='__main__':
    main()
