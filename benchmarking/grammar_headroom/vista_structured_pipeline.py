"""Finish an authorized two-node pilot, verify on Mac, then gate the full job."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time

from .structured_generation_runpod_pipeline import command, projected_full_seconds
from .analyze_structured_generation import verify


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-job',required=True,type=int)
    parser.add_argument('--control-path',default='/tmp/kv-cache-vista-501/master')
    parser.add_argument('--verified-pilot',type=Path)
    parser.add_argument('--resume-full-job',type=int)
    parser.add_argument('--full-run-name')
    args=parser.parse_args()
    if args.resume_full_job and not (args.verified_pilot and args.full_run_name):
        parser.error('Resuming requires the verified pilot and existing full run name')
    ssh=['ssh','-S',args.control_path,'-o','BatchMode=yes','-o','ConnectTimeout=15',
         'ravitejg@vista.tacc.utexas.edu']
    scratch='/scratch/11504/ravitejg'
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    ledger=Path('experiments/results')/(stamp+'__structured_generation_vista_pipeline.jsonl')

    def log(event,**data):
        item=dict(time=time.time(),event=event,**data)
        with ledger.open('a') as handle:
            handle.write(json.dumps(item)+'\n')
        print(json.dumps(item),flush=True)

    def remote(cmd):
        return command(ssh+[cmd])

    def collect(job):
        stdout=scratch+'/structured-generation-logs/sg-three-mode-'+str(job)+'.out'
        text=remote('head -n 1 '+stdout)
        name=next(word.split('=',1)[1] for word in text.split() if word.startswith('run='))
        if not name.startswith('20') or '/' in name or '..' in name:
            raise RuntimeError('Invalid run name in job log')
        target=Path('experiments/results')/name
        if target.exists():
            raise RuntimeError('Refusing to overwrite or merge local results')
        command(['rsync','-a','-e',shlex.join(ssh[:-1]),
                 ssh[-1]+':'+scratch+'/headroom_results/'+name,'experiments/results/'])
        command([sys.executable,'-m','benchmarking.grammar_headroom.analyze_structured_generation',
                 '--run-dir',str(target)])
        report=json.loads((target/'analysis/validation.json').read_text())
        if not report['passed']:
            raise RuntimeError('Independent Mac validation failed')
        for suffix in ['out','err']:
            output=remote('cat '+scratch+'/structured-generation-logs/sg-three-mode-'+str(job)+'.'+suffix)
            # Diagnostic copies stay outside the sealed GPU raw inventory.
            (target/'analysis'/('slurm.'+suffix+'.log')).write_text(output+'\n')
        log('verified_analyzed_on_mac',job=job,run=name,validation=report,
            url='http://127.0.0.1:8771/?v=three#study='+name)
        return target

    def await_job(job, collect_results=True):
        missing=0
        while True:
            rows=remote('sacct -nP -j '+str(job)+' -o JobIDRaw,State,Start,Elapsed,ExitCode').splitlines()
            row=next((line.split('|') for line in rows if line.split('|')[0]==str(job)),None)
            if row is None:
                live=remote('squeue -h -j '+str(job)+' -o "%T|%S|%M"')
                if live:
                    row=[str(job),*live.splitlines()[0].split('|'),'']
                else:
                    missing+=1
                    log('awaiting_accounting_registration',job=job,polls=missing)
                    if missing>=6:
                        raise RuntimeError('Job missing from both Slurm controller and accounting for three minutes')
                    time.sleep(30)
                    continue
            missing=0
            state=row[1].split()[0]
            eta=remote('squeue -h -j '+str(job)+' -o "%S %R"')
            log('job_status',job=job,state=state,start=row[2],elapsed=row[3],estimate=eta)
            if state=='COMPLETED':
                return collect(job) if collect_results else None
            if state not in ['PENDING','RUNNING','CONFIGURING','COMPLETING']:
                log('job_failed',job=job,exit_code=row[4],diagnostic=remote(
                    'tail -n 30 '+scratch+'/structured-generation-logs/sg-three-mode-'+str(job)+'.err'))
                raise RuntimeError('GPU phase failed; full study not advanced')
            time.sleep(30)

    def check_frozen_inputs(root):
        manifest=json.loads((root/'run_manifest.json').read_text())
        paths={scratch+'/kv_cache_research/benchmarking/grammar_headroom/'+name:value
               for name,value in manifest['code_hashes'].items()}
        paths.update({scratch+'/kv_cache_research/experiments/specs/structured_generation_headroom/manual/'+name:value
                      for name,value in manifest['representation_hashes'].items()})
        observed=remote(shlex.join(['sha256sum',*paths]))
        if {line.split(maxsplit=1)[1]:line.split()[0] for line in observed.splitlines()}!=paths:
            raise RuntimeError('Measured implementation or inputs changed; full run blocked')
        systems={cell['system'] for cell in manifest['planned_cells']}
        if systems!={'unconstrained','xgrammar','llguidance'} or manifest['workers']!=2:
            raise RuntimeError('Pilot did not use the approved three-mode two-worker configuration')

    log('authorized_workflow',pilot_job=args.pilot_job,nodes=2,partition='gh-dev',
        full_walltime='02:00:00',workflow_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        pilot=args.verified_pilot or await_job(args.pilot_job)
        if args.verified_pilot:
            verify(pilot)
        estimate=(projected_full_seconds(pilot)-300)/2+300
        log('full_projection',seconds=estimate,walltime_seconds=7200,reserve_seconds=900)
        batches=2 if estimate>6300 else 1
        batch_estimate=(estimate-300)/batches+300
        if batch_estimate>6300:
            raise RuntimeError('Even two consecutive dev jobs exceed the runtime limit and reserve')
        check_frozen_inputs(pilot)
        launcher='scripts/execute_structured_generation_vista.sh'
        entry='containers/vista_structured_generation.slurm'
        command(['rsync','-a','-e',shlex.join(ssh[:-1]),launcher,
                 ssh[-1]+':'+scratch+'/kv_cache_research/scripts/'])
        command(['rsync','-a','-e',shlex.join(ssh[:-1]),entry,
                 ssh[-1]+':'+scratch+'/kv_cache_research/containers/'])
        for name in [launcher,entry]:
            actual=remote('sha256sum '+scratch+'/kv_cache_research/'+name).split()[0]
            if actual!=hashlib.sha256(Path(name).read_bytes()).hexdigest():
                raise RuntimeError('Full-run launcher transfer verification failed')
        # Explicit user authorization covers the full run on the same two nodes
        # after independent Mac pilot verification. No duplicate job is queued.
        walltime='01:30:00' if batches==2 and batch_estimate<=4500 else '02:00:00'
        name=args.full_run_name or datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__structured_generation_headroom_full'
        if '/' in name or '..' in name or not name.endswith('__structured_generation_headroom_full'):
            raise RuntimeError('Invalid full cohort name')
        jobs=[]
        for batch in range(batches):
            check_frozen_inputs(pilot)
            if batch==0 and args.resume_full_job:
                job=args.resume_full_job; jobs.append(job)
                log('full_resumed',job=job,run=name,batch=1,batches=batches)
                full=await_job(job,collect_results=batches==1)
                continue
            output=remote('cd '+scratch+'/kv_cache_research && sbatch --parsable '
                '--job-name=sg-three-mode-full --partition=gh-dev --nodes=2 --ntasks=2 '
                '--ntasks-per-node=1 --cpus-per-task=8 --time='+walltime+' '
                '--export=ALL,PHASE=full,RUN_NAME='+name+',TOTAL_WORKERS='+str(2*batches)+',WORKER_OFFSET='+str(2*batch)+' '
                '--output='+scratch+'/structured-generation-logs/sg-three-mode-%j.out '
                '--error='+scratch+'/structured-generation-logs/sg-three-mode-%j.err '
                'containers/vista_structured_generation.slurm')
            job=int(output.splitlines()[-1].split(';')[0]); jobs.append(job)
            log('full_submitted',job=job,nodes=2,partition='gh-dev',walltime=walltime,
                batch=batch+1,batches=batches,logical_shards=2*batches,run=name)
            full=await_job(job,collect_results=batch==batches-1)
        for job in jobs[:-1]:
            for suffix in ['out','err']:
                (full/'analysis'/('slurm.'+str(job)+'.'+suffix+'.log')).write_text(remote(
                    'cat '+scratch+'/structured-generation-logs/sg-three-mode-'+str(job)+'.'+suffix)+'\n')
        log('study_complete',jobs=jobs,run=full.name)
    except Exception as error:
        log('blocked',reason=str(error))
        raise


if __name__=='__main__':
    main()
