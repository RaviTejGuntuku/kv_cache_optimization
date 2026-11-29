"""Watch the authorized Vista pilot, verify locally, then run and retrieve full continuations."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HOST = 'ravitejg@vista.tacc.utexas.edu'
REMOTE = '/scratch/11504/ravitejg'
CONTROL = '/tmp/kv-cache-vista-501/master'
SOURCE = Path('experiments/results/20261112T203524Z__structured_generation_headroom_full')


def call(args, timeout=120):
    result = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:]+result.stdout[-1000:])
    return result.stdout.strip()


def remote(command, *, retry=True):
    waiting = False
    while True:
        if retry and not Path(CONTROL).exists():
            if not waiting:
                print(json.dumps(dict(event='waiting_for_tacc_reconnection',time=time.time())),flush=True)
                waiting = True
            time.sleep(30)
            continue
        try:
            return call(['ssh','-S',CONTROL,'-o','BatchMode=yes','-o','ConnectTimeout=15',
                         '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',HOST,command],timeout=60)
        except (RuntimeError, subprocess.TimeoutExpired):
            if not retry:
                raise
            if not waiting:
                print(json.dumps(dict(event='waiting_for_tacc_reconnection',time=time.time())),flush=True)
                waiting = True
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-job', type=int, required=True)
    args = parser.parse_args()
    state_path = Path('.codex_state')/('schema-continuations-'+str(args.pilot_job)+'.json')
    state_path.parent.mkdir(exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    ledger = Path('experiments/results')/(stamp+'__schema_continuation_pipeline.jsonl')

    def log(event, **values):
        row = dict(time=time.time(), event=event, **values)
        with ledger.open('a') as handle:
            handle.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)

    def wait(job, phase):
        last = None
        while True:
            progress = remote('tail -n 2 '+shlex.quote(REMOTE+'/continuation-logs/'+phase+'-'+str(job)+'.out')+
                              ' 2>/dev/null || true')
            if 'STAGE complete_raw_ready_for_mac_verification' in progress:
                status = 'COMPLETED'
            else:
                live = remote(shlex.join(['squeue','-h','-j',str(job),'-o','%T'])+' 2>/dev/null || true')
                if live:
                    status = live.splitlines()[0]
                else:
                    state = remote(shlex.join(['sacct','-j',str(job),'--noheader','--parsable2','--allocations',
                                              '--format=State,ExitCode'])).splitlines()
                    status = state[0].split('|')[0] if state else 'PENDING'
            observed = (status, progress)
            if observed!=last:
                log('job_progress', job=job, phase=phase, state=status, progress=progress)
                last = observed
            if status=='COMPLETED':
                text = remote('cat '+shlex.quote(REMOTE+'/continuation-logs/'+phase+'-'+str(job)+'.out'))
                match = re.search(r'run=(\d{8}T\d{6}Z__schema_continuations_'+phase+r')', text)
                if not match:
                    raise RuntimeError('Run directory absent from completed job log')
                return match[1]
            if status not in ('PENDING','RUNNING','CONFIGURING','COMPLETING','REQUEUED'):
                diagnostic = remote('tail -n 40 '+shlex.quote(REMOTE+'/continuation-logs/'+phase+'-'+str(job)+'.err'))
                raise RuntimeError('Job '+str(job)+' '+status+': '+diagnostic)
            time.sleep(30)

    def collect(name, expected):
        location = REMOTE+'/headroom_results/'+name
        remote_seal = remote(shlex.join(['sha256sum',location+'/artifact_inventory.json'])) .split()[0]
        call(['rsync','-a','-e','ssh -S '+CONTROL+' -o BatchMode=yes',HOST+':'+location,'experiments/results/'], timeout=600)
        root = Path('experiments/results')/name
        assert hashlib.sha256((root/'artifact_inventory.json').read_bytes()).hexdigest()==remote_seal
        call([sys.executable,'benchmarking/setup/finalize_headroom_results.py',str(root),'--verify'],timeout=300)
        call([sys.executable,'-m','benchmarking.grammar_headroom.analyze_continuations','--run-dir',str(root),
              '--source',str(SOURCE),'--expected-count',str(expected)],timeout=600)
        summary = json.loads((root/'analysis/summary.json').read_text())
        assert summary['validation_passed'] and not summary['outcomes'].get('runtime_failure')
        log('verified_on_mac', run=name, summary=summary)
        return root

    if 'full_job' in state:
        job = state['full_job']
        log('resuming_full_monitoring',job=job)
    else:
        log('watching_pilot', job=args.pilot_job)
        collect(wait(args.pilot_job,'pilot'),3)
        name = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__schema_continuations_full'
        invocation = ['sbatch','--parsable','--partition=gh','--nodes=2','--ntasks=2','--time=03:00:00',
                      '--job-name=scfull-'+str(args.pilot_job),'--export=ALL,PHASE=full,RUN_NAME='+name,
                      '--output='+REMOTE+'/continuation-logs/full-%j.out',
                      '--error='+REMOTE+'/continuation-logs/full-%j.err','containers/vista_schema_continuations.slurm']
        log('submitting_full', nodes=2, partition='gh', runtime='03:00:00', run=name)
        # Never retry a submission automatically if its SSH response is lost.
        answer = remote('cd '+shlex.quote(REMOTE+'/kv_cache_research')+' && '+shlex.join(invocation),retry=False)
        job = int(answer.splitlines()[-1].split(';')[0])
        state.update(full_job=job,full_run=name)
        state_path.write_text(json.dumps(state,indent=2)+'\n')
        log('full_submitted', job=job, run=name)
    root = collect(wait(job,'full'),53)
    log('complete', run=str(root))


if __name__=='__main__':
    main()
