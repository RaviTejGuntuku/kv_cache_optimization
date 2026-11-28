"""Mac orchestration: test, sync, Vista job, pull, verify, analyze, publish, gate full."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from urllib.request import urlopen

from .analyze_schema_stress import analyze, verify, generation_hashes

HOST='ravitejg@vista.tacc.utexas.edu'
SCRATCH='/scratch/11504/ravitejg'
REPO=Path(__file__).resolve().parents[2]
CONTROL=f'/tmp/kv-cache-vista-{os.getuid()}/master'


def command(args):
    result=subprocess.run(args,cwd=REPO,text=True,capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Command failed: {shlex.join(args)}\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def remote(text):
    return command(['ssh','-S',CONTROL,'-o','BatchMode=yes',HOST,text])


def log(path,event,**values):
    row=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),event=event,**values)
    with path.open('a') as handle:
        handle.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def static_checks():
    for module in ['benchmarking.grammar_headroom.test_schema_stress',
                   'benchmarking.grammar_headroom.test_schema_stress_results',
                   'benchmarking.grammar_headroom.test_study_catalog']:
        command([sys.executable,'-m','unittest',module])
    command([sys.executable,'-m','benchmarking.grammar_headroom.validate_benchmark_stress'])
    command(['bash','-n','scripts/execute_schema_stress_on_vista.sh'])
    command(['bash','-n','benchmarking/setup/sync_to_vista.sh'])
    command([sys.executable,'-m','benchmarking.grammar_headroom.run_schema_stress',
             '--phase','pilot','--output','/tmp/schema-stress-static-only','--dry-run'])


def ensure_viewer():
    # A running old interpreter needs restarting to load the new catalog code.
    pids=command(['lsof','-nP','-iTCP:8771','-sTCP:LISTEN','-t']).splitlines() if subprocess.run(
        ['lsof','-nP','-iTCP:8771','-sTCP:LISTEN','-t'],capture_output=True).returncode==0 else []
    for pid in pids:
        cmd=command(['ps','-p',pid,'-o','command='])
        if 'benchmarking.grammar_headroom.serve_followup' not in cmd:
            raise RuntimeError('Port 8771 belongs to another service; results are analyzed but viewer was not replaced')
        os.kill(int(pid),15)
    for _ in range(30):
        if subprocess.run(['lsof','-nP','-iTCP:8771','-sTCP:LISTEN','-t'],capture_output=True).returncode:
            break
        time.sleep(.1)
    with open('/tmp/schema-stress-viewer.log','a') as output:
        subprocess.Popen([sys.executable,'-m','benchmarking.grammar_headroom.serve_followup',
                          '--catalog','--data','experiments/results','--port','8771'],
                         cwd=REPO,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(50):
        try:
            with urlopen('http://127.0.0.1:8771/latest.json',timeout=30) as response:
                json.load(response)
            return
        except OSError:
            time.sleep(.2)
    raise RuntimeError('Viewer did not start; inspect /tmp/schema-stress-viewer.log')


def full_minutes(pilot):
    import hashlib
    verify(pilot)
    manifest=json.loads((pilot/'run_manifest.json').read_text())
    if manifest['phase']!='pilot':
        raise ValueError('The full-run gate requires a pilot result')
    spec=REPO/manifest.get('spec_root','experiments/specs/20261108__benchmark_schema_stress')/'tasks.json'
    if hashlib.sha256(spec.read_bytes()).hexdigest()!=manifest['task_manifest_sha256']:
        raise ValueError('Task manifest changed since the pilot; a new pilot is required')
    from .schema_stress_protocol import grid
    if manifest['planned_cells']!=grid(json.loads(spec.read_text()),'pilot'):
        raise ValueError('Pilot grid does not match the selected study')
    for name, expected in generation_hashes(manifest['code_hashes']).items():
        if hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Implementation changed since the pilot: '+name)
    seconds=manifest['finished_at']-manifest['started_at']
    full_cells=len(json.loads(spec.read_text()))*16
    return max(60,math.ceil((seconds*full_cells/len(manifest['planned_cells'])*1.35+900)/900)*15)


def submit(phase,minutes,ledger,partition=None):
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    name=f'{stamp}__schema_stress_{phase}'
    partition=partition or ('gh-dev' if phase=='pilot' else 'gh')
    if partition=='gh-dev' and minutes>120:
        raise ValueError('gh-dev permits at most two hours; use gh for this full-run estimate')
    hours,mins=divmod(minutes,60)
    walltime=f'{hours:02d}:{mins:02d}:00'
    log(ledger,'allocation_scope',nodes=1,partition=partition,walltime=walltime,run=name)
    # User authorized pilot and full submission; no RunPod or container build.
    remote(f'mkdir -p {SCRATCH}/schema-stress-logs')
    args=['sbatch','--parsable','--account=CCR26042',f'--partition={partition}',
          '--nodes=1','--ntasks=1','--cpus-per-task=8',f'--time={walltime}',
          f'--job-name=schema-stress-{phase}',f'--output={SCRATCH}/schema-stress-logs/%x-%j.out',
          f'--error={SCRATCH}/schema-stress-logs/%x-%j.err',f'--export=ALL,MODE={phase},RUN_NAME={name}',
          'scripts/execute_schema_stress_on_vista.sh']
    text=remote(f'cd {SCRATCH}/kv_cache_research && '+shlex.join(args))
    job=text.splitlines()[-1].split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected Slurm submission response: '+text)
    log(ledger,'submitted',job_id=job,run=name)
    return job,name


def collect(job,name,ledger):
    last=None
    while True:
        state=remote(shlex.join(['squeue','-h','-j',job,'-o','%T|%M|%R']))
        if not state:
            break
        if state!=last:
            log(ledger,'scheduler',job_id=job,status=state)
            last=state
        if state.startswith('RUNNING'):
            phase='pilot' if name.endswith('_pilot') else 'full'
            tail=remote(f'tail -n 2 {SCRATCH}/schema-stress-logs/schema-stress-{phase}-{job}.out 2>/dev/null || true')
            if tail:
                log(ledger,'progress',job_id=job,tail=tail)
        time.sleep(30)
    accounting=remote(shlex.join(['sacct','-n','-P','-j',job,'--format=State,ExitCode,ElapsedRaw']))
    log(ledger,'job_finished',job_id=job,accounting=accounting)
    local=REPO/'experiments/results'/name
    if local.exists():
        raise RuntimeError('Refusing to merge with an existing local run: '+str(local))
    available=remote(f'test -d {SCRATCH}/headroom_results/{shlex.quote(name)} && echo exists || true')
    if not available:
        phase='pilot' if name.endswith('_pilot') else 'full'
        diagnostics=remote(f'tail -n 60 {SCRATCH}/schema-stress-logs/schema-stress-{phase}-{job}.out {SCRATCH}/schema-stress-logs/schema-stress-{phase}-{job}.err 2>/dev/null || true')
        log(ledger,'failed_before_raw_directory',diagnostics=diagnostics)
        raise RuntimeError('Job produced no result directory; see pipeline ledger diagnostics')
    command(['rsync','-a','-e',f'ssh -S {CONTROL} -o BatchMode=yes',
             f'{HOST}:{SCRATCH}/headroom_results/{name}',str(REPO/'experiments/results')+'/'])
    log(ledger,'pulled',run=name)
    if not accounting.splitlines() or not accounting.splitlines()[0].startswith('COMPLETED|0:0|'):
        raise RuntimeError('Slurm job did not complete; artifacts preserved locally, analysis/full launch blocked')
    report=analyze(local)
    log(ledger,'verified_and_analyzed_on_mac',run=name,validation=report)
    ensure_viewer()
    with urlopen('http://127.0.0.1:8771/latest.json',timeout=30) as response:
        catalog=json.load(response)
    if not any(s['id']==name for s in catalog['studies']):
        raise RuntimeError('Analyzed study was not registered in the website')
    log(ledger,'website_registered',run=name,url='http://127.0.0.1:8771/?v=2#study='+name)
    return local


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['pilot','full','all','collect'])
    ap.add_argument('--pilot-dir',type=Path)
    ap.add_argument('--job-id')
    ap.add_argument('--run-name')
    ap.add_argument('--partition',choices=['gh-dev','gh'],help='Override partition within its published limits')
    args=ap.parse_args()
    os.chdir(REPO)
    timestamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    ledger=REPO/'experiments/results'/f'{timestamp}__schema_stress_pipeline.jsonl'
    ledger.parent.mkdir(exist_ok=True)
    if args.stage=='collect':
        if not args.job_id or not args.job_id.isdigit() or not args.run_name:
            ap.error('collect requires --job-id and --run-name')
        import re
        if not re.fullmatch(r'\d{8}T\d{6}Z__schema_stress_(pilot|full)',args.run_name):
            ap.error('Invalid run name')
        collect(args.job_id,args.run_name,ledger)
        return
    static_checks()
    log(ledger,'static_checks_passed')
    command(['ssh','-S',CONTROL,'-O','check',HOST])
    command(['bash','benchmarking/setup/sync_to_vista.sh','ravitejg'])
    log(ledger,'synced')
    if args.stage in ['pilot','all']:
        job,name=submit('pilot',60,ledger,args.partition)
        pilot=collect(job,name,ledger)
    else:
        if not args.pilot_dir:
            ap.error('full requires --pilot-dir')
        pilot=args.pilot_dir.resolve()
    if args.stage in ['full','all']:
        minutes=full_minutes(pilot)
        log(ledger,'full_gate_passed',pilot=str(pilot),full_minutes=minutes)
        job,name=submit('full',minutes,ledger,args.partition)
        collect(job,name,ledger)


if __name__=='__main__':
    main()
