"""Monitor an approved RunPod pilot, verify on Mac, then gate the full study."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .analyze_structured_generation import verify


def command(args, **kwargs):
    result=subprocess.run(args,text=True,capture_output=True,**kwargs)
    if result.returncode:
        raise RuntimeError('Command failed: '+result.stderr[-4000:]+result.stdout[-1000:])
    return result.stdout.strip()


def projected_full_seconds(root, coverage=None):
    records=[json.loads(p.read_text()) for p in (root/'raw').glob('*/final.json')]
    cold=[r for r in records if r['phase']=='pilot']
    count=len({r['task_id'] for r in cold})
    # Cold cases span five schemas. Use measured warm cases when available;
    # otherwise retain generation cost and replace setup by fresh-matcher cost.
    if coverage is None:
        return sum(r['timings']['T_request'] for r in cold)/count*24*2*1.2+300
    total=0.
    for system,supported_ids in coverage.items():
        own=[r for r in cold if r['system']==system]
        generated=[r for r in own if r['status']!='unsupported_schema']
        rejected=[r for r in own if r['status']=='unsupported_schema']
        warm={r['task_id']:r for r in records if r['phase']=='warm' and r['system']==system}
        if supported_ids and not generated:
            raise RuntimeError('Pilot did not exercise a supported '+system+' case')
        supported_mean=sum(r['timings']['T_request'] for r in generated)/len(generated) if generated else 0.
        rejected_mean=sum(r['timings']['T_request'] for r in rejected)/len(rejected) if rejected else 0.
        cold_by_task={r['task_id']:r for r in generated}
        warm_setup=sum(r['timings'].get('T_setup',0.) for r in warm.values())/len(warm) if warm else None
        generation_mean=sum(r['timings']['T_request']-r['timings'].get('T_setup',0.) for r in generated)/len(generated) if generated else 0.
        for task in supported_ids:
            cold_row=cold_by_task.get(task)
            total+=cold_row['timings']['T_request'] if cold_row else supported_mean
            if task in warm:
                total+=warm[task]['timings']['T_request']
            elif warm_setup is not None:
                total+=(cold_row['timings']['T_request']-cold_row['timings'].get('T_setup',0.) if cold_row else generation_mean)+warm_setup
            else:
                total+=cold_row['timings']['T_request'] if cold_row else supported_mean
        total+=2*rejected_mean*(24-len(supported_ids))
    return total*1.2+300


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--env',type=Path,default=Path.home()/'.runpod_idle_guard/kv_cache.env')
    parser.add_argument('--pilot-only',action='store_true')
    args=parser.parse_args()
    session=json.loads(args.session.read_text())
    guard=['bash','scripts/runpod_idle_guard.sh','--env',str(args.env)]
    endpoint=dict(line.split('=',1) for line in command(guard+['--resolve-ssh']).splitlines() if '=' in line)
    if endpoint['RUNPOD_POD_ID']!=session['pod_id']:
        raise RuntimeError('Guard resolves a different pod from the approved session')
    key=command(['bash','-c','source "$1"; printf "%s" "$RUNPOD_SSH_KEY"','_',str(args.env)])
    ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=accept-new',
         '-i',key,'-p',endpoint['RUNPOD_SSH_PORT'],'root@'+endpoint['RUNPOD_SSH_HOST']]
    transport=shlex.join(ssh[:-1]); target=ssh[-1]
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    ledger=Path('experiments/results')/(stamp+'__structured_generation_runpod_pipeline.jsonl')
    def log(event,**data):
        row=dict(time=time.time(),event=event,**data)
        with ledger.open('a') as handle:
            handle.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    def remote(text):
        return command(ssh+[text])
    def stop(deadline=False):
        env=dict(os.environ,**({'RUNPOD_DEADLINE_STOP':'1'} if deadline else {}))
        command(guard+['--stop'],env=env)
        log('pod_stopped',deadline=deadline,pod_id=session['pod_id'])
    def collect(name):
        local=Path('experiments/results')/name
        if local.exists():
            raise RuntimeError('Refusing to merge or overwrite a local run')
        command(['rsync','-a','-e',transport,target+':/workspace/headroom_results/'+name,'experiments/results/'])
        command([sys.executable,'-m','benchmarking.grammar_headroom.analyze_structured_generation','--run-dir',str(local)])
        report=json.loads((local/'analysis/validation.json').read_text())
        log('verified_analyzed_on_mac',run=name,validation=report,
            url='http://127.0.0.1:8771/?v=10#study='+name)
        return local
    def await_run(name,pid):
        while True:
            if time.time()>=session['deadline']:
                stop(deadline=True)
                raise RuntimeError('Approved session deadline reached; pod stopped, disk retained')
            marker='/workspace/structured-generation-logs/'+name+'.exit'
            state=remote('if test -f '+marker+'; then cat '+marker+'; elif kill -0 '+str(int(pid))+' 2>/dev/null; then echo RUNNING; else echo LOST; fi')
            tail=remote('tail -n 2 /workspace/structured-generation-logs/'+name+'.out; tail -n 2 /workspace/structured-generation-logs/'+name+'-worker-0.out 2>/dev/null || true')
            log('progress',run=name,state=state,tail=tail)
            if state=='0':
                return collect(name)
            if state!='RUNNING':
                diagnostic=remote('tail -n 30 /workspace/structured-generation-logs/'+name+'.err; tail -n 30 /workspace/structured-generation-logs/'+name+'-worker-0.err 2>/dev/null || true')
                log('remote_failed',run=name,diagnostic=diagnostic)
                raise RuntimeError('Remote phase failed; preserve pod disk and all raw artifacts')
            time.sleep(30)
    def check_inputs(run):
        manifest=json.loads((run/'run_manifest.json').read_text())
        code=manifest['code_hashes']
        for name in code:
            if Path(name).name!=name or not name.endswith('.py'):
                raise RuntimeError('Invalid implementation source name')
        code_root='/root/kv_cache_research/benchmarking/grammar_headroom/'
        actual=remote(shlex.join(['sha256sum',*[code_root+name for name in code]]))
        observed={Path(line.split(maxsplit=1)[1]).name:line.split()[0] for line in actual.splitlines()}
        if observed!=code:
            raise RuntimeError('Implementation changed after verification; next stage blocked')
        inputs=manifest.get('representation_hashes',{})
        for name in inputs:
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise RuntimeError('Invalid representation path')
        if inputs:
            base='/root/kv_cache_research/experiments/specs/structured_generation_headroom/manual/'
            actual=remote(shlex.join(['sha256sum',*[base+name for name in inputs]]))
            observed={line.split(maxsplit=1)[1][len(base):]:line.split()[0] for line in actual.splitlines()}
            if observed!=inputs:
                raise RuntimeError('Manual inputs changed after verification; next stage blocked')
    def launch_phase(phase):
        name=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__structured_generation_headroom_'+phase
        invocation=shlex.join(['env','PHASE='+phase,'RUN_NAME='+name,'RUNPOD_POD_ID='+session['pod_id'],
            'SESSION_DEADLINE='+str(session['deadline']),'WORKERS=1','MODEL_IDS=Qwen/Qwen3-8B',
            'bash','scripts/execute_structured_generation_runpod.sh'])
        marker='/workspace/structured-generation-logs/'+name
        wrapped=invocation+'; result=$?; printf "%s\\n" "$result" > '+marker+'.exit; exit "$result"'
        launch='cd /root/kv_cache_research || exit 1; nohup bash -c '+shlex.quote(wrapped)+' > '+marker+'.out 2> '+marker+'.err < /dev/null & echo $!'
        pid=remote(launch)
        log(phase+'_started',run=name,pid=pid)
        return await_run(name,pid)
    log('approved_session',**session,workflow_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        pilot=await_run(session['run'],session['pid'])
        verify(pilot)
        if json.loads((pilot/'run_manifest.json').read_text()).get('purpose')=='integration_smoke':
            check_inputs(pilot)
            pilot=launch_phase('pilot')
            verify(pilot)
        if args.pilot_only:
            log('pilot_verified_full_on_hold',run=pilot.name)
            return
        coverage=json.loads(Path(session['coverage_path']).read_text())['executable_schemas'] if session.get('coverage_path') else None
        estimate=projected_full_seconds(pilot,coverage)
        remaining=session['deadline']-time.time()
        log('full_runtime_projection',estimated_seconds=estimate,remaining_seconds=remaining)
        if estimate>remaining-180:
            raise RuntimeError('Full projection exceeds approved time remaining; pilot preserved, no billing extension authorized')
        check_inputs(pilot)
        full=launch_phase('full')
        log('study_complete',run=full.name)
    except Exception as error:
        log('blocked',reason=str(error))
        raise
    finally:
        # Stop is reversible and retains disk if synchronization cannot finish.
        stop(deadline=time.time()>=session['deadline'])


if __name__=='__main__':
    main()
