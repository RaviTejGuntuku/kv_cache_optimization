"""Monitor the authorized Vista pilot, verify on Mac, then run two dev batches."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

SSH=['ssh','-S','/tmp/kv-cache-vista-501/master','-o','BatchMode=yes','-o','ConnectTimeout=15','ravitejg@vista.tacc.utexas.edu']
SCRATCH='/scratch/11504/ravitejg'


def command(args):
    result=subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=1800)
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:]+result.stdout[-1000:])
    return result.stdout


def remote(text):return command(SSH+[text])


def projection(root, workers=4):
    rows=[json.loads(p.read_text()) for p in (root/'raw').glob('*/final.json')]
    manifest=json.loads((root/'run_manifest.json').read_text())
    from .run_headroom44 import load_inputs,plan
    tasks,_=load_inputs()
    cells=plan(tasks,'full')
    predictions={}
    for model in {r['model'] for r in rows}:
        for mode in ['unconstrained','xgrammar','llguidance']:
            own=[r for r in rows if r['model']==model and r['system']==mode]
            control=next(r['timings']['T_request'] for r in own if r['task_id']=='benchmark-control-01')
            qcontrol=next(r['timings']['T_request'] for r in rows if r['model']=='Qwen/Qwen3-8B'
                          and r['system']==mode and r['task_id']=='benchmark-control-01')
            ratio=max(.7,min(3.,control/max(.1,qcontrol)))
            for cohort in ['stress','easier']:
                local=[r['timings']['T_request'] for r in own if r['task']['cohort']==cohort]
                reference=[r['timings']['T_request'] for r in rows if r['model']=='Qwen/Qwen3-8B'
                           and r['system']==mode and r['task']['cohort']==cohort]
                predictions[model,mode,cohort]=1.25*max(sum(local)/len(local),sum(reference)/len(reference)*ratio)
    tasks_by_id={t['task_id']:t for t in tasks}
    task_index={t['task_id']:i for i,t in enumerate(tasks)}
    models=list(dict.fromkeys(c['model'] for c in cells))
    shard=[0.]*workers
    for c in cells:
        worker=(task_index[c['task_id']]+models.index(c['model']))%workers
        shard[worker]+=predictions[c['model'],c['system'],tasks_by_id[c['task_id']]['cohort']]
    # Each of four logical workers loads all four models, with a startup floor.
    loads=manifest.get('worker_manifests',[manifest])[0]['model_loading']
    loading=sum(v.get('ready_after_seconds',v['seconds']) for v in loads.values())
    return [seconds+max(300,loading) for seconds in shard]


def batch_plan(pilot):
    for batches in range(1,5):
        projected=projection(pilot,workers=2*batches)
        if max(projected)<=6300:
            return batches,projected
    raise RuntimeError('Pilot projection exceeds four two-node dev batches with reserve')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-job',type=int,required=True)
    parser.add_argument('--verified-pilot',type=Path)
    args=parser.parse_args()
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    ledger=Path('experiments/results')/(stamp+'__headroom44_vista_pipeline.jsonl')
    def log(event,**values):
        row=dict(time=time.time(),event=event,**values)
        with ledger.open('a') as handle:handle.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    def wait(job):
        previous=None
        while True:
            lines=remote(f'sacct -nP -j {job} -o JobIDRaw,State,Elapsed,ExitCode').splitlines()
            row=next((s.split('|') for s in lines if s.split('|')[0]==str(job)),None)
            if row is None:
                live=remote(f'squeue -h -j {job} -o "%T|%M|%S|%R"').strip()
                if not live:raise RuntimeError('Job absent from controller/accounting: '+str(job))
                state=live.split('|')[0]
            else:
                state=row[1].split()[0]
            if state!=previous:
                log('job_status',job=job,state=state,queue=remote(f'squeue -h -j {job} -o "%S %R"').strip())
                previous=state
            if state=='COMPLETED':return
            if state not in ['PENDING','RUNNING','CONFIGURING','COMPLETING']:
                diagnostic=remote(f'tail -n 40 {SCRATCH}/structured-generation-logs/headroom44-{job}.err')
                log('job_failed',job=job,diagnostic=diagnostic)
                raise RuntimeError('Job failed; no model retries or full advancement')
            time.sleep(30)
    def collect(job):
        line=remote(f'head -n 1 {SCRATCH}/structured-generation-logs/headroom44-{job}.out')
        name=next(word.split('=',1)[1] for word in line.split() if word.startswith('run='))
        if '/' in name or '..' in name:raise RuntimeError('Invalid result directory')
        local=Path('experiments/results')/name
        if local.exists():raise RuntimeError('Refusing result overwrite')
        command(['rsync','-a','-e',shlex.join(SSH[:-1]),SSH[-1]+':'+SCRATCH+'/headroom_results/'+name,'experiments/results/'])
        command([sys.executable,'-m','benchmarking.grammar_headroom.analyze_headroom44','--run-dir',str(local)])
        for suffix in ['out','err']:
            (local/'analysis'/('slurm.'+suffix+'.log')).write_text(remote(f'cat {SCRATCH}/structured-generation-logs/headroom44-{job}.{suffix}'))
        log('verified_on_mac',job=job,run=name,url='http://127.0.0.1:8771/?v=44#study='+name)
        return local
    def check_frozen(root):
        m=json.loads((root/'run_manifest.json').read_text())
        paths={'benchmarking/grammar_headroom/'+name:value for name,value in m['code_hashes'].items()}
        paths.update(m['representation_hashes'])
        text=remote('cd '+SCRATCH+'/kv_cache_research && '+shlex.join(['sha256sum',*paths]))
        actual={s.split(maxsplit=1)[1]:s.split()[0] for s in text.splitlines()}
        if actual!=paths:raise RuntimeError('Frozen code/representations changed since pilot')
    log('authorized_pipeline',pilot_job=args.pilot_job,full_nodes=2,max_full_batches=4,
        partition='gh-dev',walltime_per_full_batch_seconds=7200,main_records=528)
    try:
        if args.verified_pilot:
            from .analyze_headroom44 import report
            pilot=args.verified_pilot
            report(pilot)
            log('recovered_pilot_verified_on_mac',job=args.pilot_job,run=pilot.name)
        else:
            wait(args.pilot_job)
            pilot=collect(args.pilot_job)
        batches,projected=batch_plan(pilot)
        log('full_projection',batches=batches,logical_worker_seconds=projected,reserved_limit_seconds=6300)
        check_frozen(pilot)
        full_name=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__structured_generation_headroom_full'
        jobs=[]
        for batch in range(batches):
            check_frozen(pilot)
            cmd=['sbatch','--parsable','--job-name=headroom44-full','--partition=gh-dev','--nodes=2','--ntasks=2',
                 '--ntasks-per-node=1','--cpus-per-task=8','--time=02:00:00',
                 '--export=ALL,PHASE=full,RUN_NAME='+full_name+',TOTAL_WORKERS='+str(2*batches)+',WORKER_OFFSET='+str(batch*2),
                 '--output='+SCRATCH+'/structured-generation-logs/headroom44-%j.out',
                 '--error='+SCRATCH+'/structured-generation-logs/headroom44-%j.err','containers/vista_headroom44.slurm']
            result=remote('cd '+SCRATCH+'/kv_cache_research && '+shlex.join(cmd))
            job=int(result.strip().splitlines()[-1].split(';')[0]);jobs.append(job)
            log('full_submitted',job=job,batch=batch+1,batches=batches,nodes=2,walltime='02:00:00',run=full_name)
            wait(job)
        full=collect(jobs[-1])
        log('study_complete',run=full.name,jobs=jobs)
    except Exception as error:
        log('stopped_before_advancement',reason=str(error))
        raise


if __name__=='__main__':main()
