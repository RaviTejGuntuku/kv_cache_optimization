"""Execute the approved two-A100 seven-hour session; verify/analyze only on Mac."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from .headroom44_pipeline import projection
from .runpod_three_mode_pipeline import verified_merge

ENV = '/Users/tejguntuku/.runpod_idle_guard/kv_cache.env'
GUARD = ['bash','scripts/runpod_idle_guard.sh','--env',ENV]
ROOT = '/root/kv_cache_research'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Pipeline:
    def __init__(self, gpus=2, max_rate=2.78, gpu_match="A100-SXM4-80GB"):
        self.gpus, self.max_rate, self.gpu_match = gpus, max_rate, gpu_match
        self.deadline = time.time()+60
        self.output = Path('experiments/results')
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        self.ledger = self.output/(stamp+'__headroom44_runpod_pipeline.jsonl')
        self.ssh = None
        self.pod = None
        self.active_pid = None
    def log(self,event,**values):
        row=dict(time=time.time(),event=event,**values)
        with self.ledger.open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    def call(self,args,*,stopping=False,**kwargs):
        limit=120 if stopping else min(1800,max(1,self.deadline-time.time()-30))
        result=subprocess.run(args,text=True,capture_output=True,timeout=limit,**kwargs)
        if result.returncode:raise RuntimeError(result.stderr[-3000:]+result.stdout[-1000:])
        return result.stdout.strip()
    def remote(self,text):return self.call(self.ssh+[text])
    def connect(self):
        endpoint=dict(line.split('=',1) for line in self.call(GUARD+['--resolve-ssh']).splitlines() if '=' in line)
        self.pod=endpoint['RUNPOD_POD_ID']
        if float(endpoint['RUNPOD_POD_COST_PER_HR'])>self.max_rate+.00001:
            raise RuntimeError('Pod price exceeds approved session rate')
        data=self.call(['bash','-c','source "$1"; printf "%s\\n%s\\n%s\\n" "$RUNPOD_SSH_KEY" "$RUNPOD_POD_NAME" "$RUNPOD_MAX_SESSION_SECONDS"','_',ENV]).splitlines()
        state=Path.home()/'.runpod_idle_guard'/(data[1]+'.state')
        values=dict(line.split('=',1) for line in state.read_text().splitlines() if '=' in line)
        self.deadline=int(values['SESSION_STOP_AT'])
        if not self.deadline or self.deadline-time.time()>int(data[2])+5:
            raise RuntimeError('Expected the approved guard session deadline')
        self.ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=accept-new',
                  '-i',data[0],'-p',endpoint['RUNPOD_SSH_PORT'],'root@'+endpoint['RUNPOD_SSH_HOST']]
        self.log('connected',pod=self.pod,rate_per_hour=endpoint['RUNPOD_POD_COST_PER_HR'],deadline=self.deadline)
    def launch(self,phase):
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        name=stamp+'__structured_generation_headroom_'+('pilot' if phase=='setup' else phase)
        log='/workspace/structured-generation-logs/'+name+'-'+phase
        args=['env','RUNPOD_POD_ID='+self.pod,'SESSION_DEADLINE='+str(self.deadline),'PHASE='+phase,'HEADROOM44_GPUS='+str(self.gpus),'HEADROOM44_GPU_MATCH='+self.gpu_match]
        if phase!='setup':args.append('RUN_NAME='+name)
        args+=['bash','scripts/execute_headroom44_runpod.sh']
        remaining=max(1,int(self.deadline-time.time()-120))
        invocation='cd '+ROOT+'; '+shlex.join(args)+' > '+shlex.quote(log+'.out')+' 2> '+shlex.quote(log+'.err')+'; result=$?; echo "$result" > '+shlex.quote(log+'.exit')
        text='mkdir -p /workspace/structured-generation-logs; nohup timeout --signal=TERM --kill-after=30s '+str(remaining)+'s bash -c '+shlex.quote(invocation)+' </dev/null >/dev/null 2>&1 & echo $!'
        self.active_pid=int(self.remote(text).splitlines()[-1])
        self.log('stage_started',phase=phase,name=name,pid=self.active_pid)
        last=None
        while True:
            status=self.remote('if test -f '+shlex.quote(log+'.exit')+'; then cat '+shlex.quote(log+'.exit')+'; else echo RUNNING; fi')
            if status!='RUNNING':
                if status!='0':
                    diagnostic=self.remote('tail -n 35 '+shlex.quote(log+'.err')+'; tail -n 15 '+shlex.quote(log+'.out'))
                    raise RuntimeError('Stage failed '+phase+': '+diagnostic)
                self.active_pid=None
                self.log('stage_completed',phase=phase,name=name)
                return name
            # Main stage logs are small; worker logs contain token-level progress.
            progress=self.remote('tail -n 2 '+shlex.quote(log+'.out')+' 2>/dev/null || true')
            if progress!=last:
                self.log('stage_progress',phase=phase,progress=progress)
                last=progress
            if time.time()+180>=self.deadline:raise TimeoutError('Approved session deadline approaching')
            time.sleep(30)
    def collect(self,name):
        staging=self.output/('.staging-'+name)
        staging.mkdir(exist_ok=False)
        sources=[]
        for index in range(self.gpus):
            source='/workspace/headroom44-workers/'+name+'/worker-'+str(index)
            seals=self.remote(shlex.join(['sha256sum',source+'/artifact_inventory.json',source+'/SHA256SUMS']))
            self.call(['rsync','-a','-e',shlex.join(self.ssh[:-1]),self.ssh[-1]+':'+source,str(staging)+'/'])
            local=staging/('worker-'+str(index));sources.append(local)
            expected={Path(line.split(maxsplit=1)[1]).name:line.split()[0] for line in seals.splitlines()}
            if expected!={n:sha(local/n) for n in ['artifact_inventory.json','SHA256SUMS']}:
                raise RuntimeError('Remote seal changed during transfer')
        target=self.output/name
        manifest=verified_merge(target,sources)
        expected=42 if manifest['phase']=='pilot' else 528
        if len(manifest['planned_cells'])!=expected:raise RuntimeError('Unexpected cohort count')
        self.call([sys.executable,'benchmarking/setup/finalize_headroom_results.py',str(target)])
        self.call([sys.executable,'-m','benchmarking.grammar_headroom.analyze_headroom44','--run-dir',str(target)])
        self.log('verified_on_mac',run=name,records=expected,url='http://127.0.0.1:8771/?v=44#study='+name)
        return target
    def frozen(self,pilot):
        m=json.loads((pilot/'run_manifest.json').read_text())
        paths={'benchmarking/grammar_headroom/'+name:value for name,value in m['code_hashes'].items()}
        paths.update(m['representation_hashes']);paths.update(self.launch_hashes)
        text=self.remote('cd '+ROOT+' && '+shlex.join(['sha256sum',*paths]))
        observed={line.split(maxsplit=1)[1]:line.split()[0] for line in text.splitlines()}
        if observed!=paths:raise RuntimeError('Frozen measured inputs/source changed')
    def stop(self,success):
        if self.ssh and self.active_pid:
            try:self.remote('kill -TERM -- -'+str(self.active_pid)+' 2>/dev/null || kill -TERM '+str(self.active_pid)+' 2>/dev/null || true')
            except Exception:pass
        # All measured artifacts are verified locally on success. On any failure,
        # stop billing immediately and retain remote disks for recovery.
        force=not success or time.time()+180>=self.deadline
        env=dict(os.environ,**({'RUNPOD_DEADLINE_STOP':'1'} if force else {}))
        try:
            self.call(GUARD+['--stop'],stopping=True,env=env)
        except Exception:
            self.log('sync_stop_retry_as_immediate_stop',pod=self.pod)
            self.call(GUARD+['--stop'],stopping=True,env=dict(os.environ,RUNPOD_DEADLINE_STOP='1'))
        self.log('pod_stopped',pod=self.pod,results_verified=success,deadline_stop=force)
    def run(self):
        success=False
        alarm=None
        try:
            self.connect()
            alarm=signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Approved session deadline')))
            signal.setitimer(signal.ITIMER_REAL,max(.1,self.deadline-time.time()-120))
            self.launch_hashes={p:sha(p) for p in ['scripts/execute_headroom44_runpod.sh',
                'experiments/specs/structured_generation_headroom/requirements-smoke.txt','benchmarking/setup/finalize_headroom_results.py']}
            self.launch('setup')
            pilot=self.collect(self.launch('pilot'))
            self.frozen(pilot)
            projected=projection(pilot,workers=self.gpus)
            self.log('full_forecast',worker_seconds=projected,remaining_seconds=self.deadline-time.time())
            if max(projected)>self.deadline-time.time()-300:
                raise RuntimeError('Full projection exceeds remaining approved session; no unapproved extension')
            full=self.collect(self.launch('full'))
            self.frozen(pilot)
            m=json.loads((pilot/'run_manifest.json').read_text());n=json.loads((full/'run_manifest.json').read_text())
            for key in ['code_hashes','representation_hashes','packages','source_manifest_sha256','hardware','timing_contract']:
                if m[key]!=n[key]:raise RuntimeError('Pilot/full measurement contract mismatch: '+key)
            success=True
            self.log('study_complete',run=full.name)
        except BaseException as error:
            self.log('stopped_before_advancement',reason=str(error))
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            if alarm is not None:signal.signal(signal.SIGALRM,alarm)
            self.stop(success)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus',type=int,choices=[2,4],default=2)
    parser.add_argument('--max-rate',type=float,default=2.78)
    parser.add_argument('--gpu-match',default='A100-SXM4-80GB')
    args=parser.parse_args()
    Pipeline(args.gpus,args.max_rate,args.gpu_match).run()
