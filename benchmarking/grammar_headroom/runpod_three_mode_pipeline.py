"""Coordinate approved three-mode workers across guarded RunPod sessions; analyze on Mac."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from benchmarking.setup.finalize_headroom_results import _inventory
from .structured_generation_merge import merge

SYSTEMS = {'unconstrained', 'xgrammar', 'llguidance'}
CONTRACT = ['normalization_version','representation_hashes','source_manifest_sha256','code_hashes','packages','budgets','score_profile','workers']

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verified_merge(output, sources):
    inventories = []
    for source in sources:
        expected = json.loads((source/'artifact_inventory.json').read_text())['files']
        if _inventory(source) != expected:
            raise RuntimeError('Source worker inventory mismatch: '+str(source))
        inventories.append(expected)
    manifest = merge(output, sources)
    expected_raw = {r['path']:r['sha256'] for rows in inventories for r in rows if r['path'].startswith('raw/')}
    if {r['path']:r['sha256'] for r in _inventory(output) if r['path'].startswith('raw/')} != expected_raw:
        raise RuntimeError('Merged raw bytes differ from verified sources')
    for index, source in enumerate(sources):
        dest = output/'analysis/provenance'/('worker-'+str(index)); dest.mkdir(parents=True)
        for name in ['artifact_inventory.json','SHA256SUMS','run_manifest.json']:
            shutil.copy2(source/name, dest/name)
    return manifest

def forecast(root, workers):
    records = [json.loads(p.read_text()) for p in (root/'raw').glob('*/final.json')]
    manifests = json.loads((root/'run_manifest.json').read_text())['worker_manifests']
    hardware = {m['worker_index']:m['hardware']['gpu'] for m in manifests}
    costs = []
    for index in range(workers):
        own = [r for r in records if r['gpu']==hardware[index]]
        total = 0.
        for system in SYSTEMS:
            cold = [r['timings']['T_request'] for r in own if r['system']==system and r['phase']=='pilot']
            warm = [r['timings']['T_request'] for r in own if r['system']==system and r['phase']=='warm']
            if not cold:
                raise RuntimeError('Pilot lacks this hardware/system: '+hardware[index]+'/'+system)
            total += (24//workers)*(sum(cold)/len(cold)+sum(warm or cold)/len(warm or cold))
        costs.append(total*1.2+300)
    return max(costs), dict(per_worker_seconds=costs, hardware=hardware, margin=1.2, reserve_seconds=300)

class Pipeline:
    def __init__(self, session, output_root):
        self.session, self.output_root = session, output_root
        self.deadline = min([session['deadline']]+[p.get('deadline', session['deadline']) for p in session['pods']])
        self.pods = session['pods']; self.workers = sum(p.get('gpu_count',1) for p in self.pods)
        self.ledger = output_root/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__three_mode_pipeline.jsonl')
    def log(self, event, **data):
        line = json.dumps(dict(time=time.time(), event=event, **data)); print(line, flush=True)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open('a') as stream: stream.write(line+'\n')
    def call(self, args, stopping=False, **kwargs):
        remaining = self.deadline-time.time()
        if remaining<=0 and not stopping: raise TimeoutError('Approved deadline reached')
        result = subprocess.run(args, text=True, capture_output=True, timeout=120 if stopping else max(1,remaining), **kwargs)
        if result.returncode: raise RuntimeError(result.stderr[-3000:]+result.stdout[-1000:])
        return result.stdout.strip()
    def guard(self, pod):
        return ['bash','scripts/runpod_idle_guard.sh','--env',pod['env']]
    def connect(self, pod):
        endpoint = dict(line.split('=',1) for line in self.call(self.guard(pod)+['--resolve-ssh']).splitlines() if '=' in line)
        if (endpoint['RUNPOD_POD_ID'],endpoint['RUNPOD_SSH_HOST'],int(endpoint['RUNPOD_SSH_PORT'])) != (pod['pod_id'],pod['host'],int(pod['port'])):
            raise RuntimeError('Guard endpoint does not match approved session')
        key = self.call(['bash','-c','source "$1"; printf "%s" "$RUNPOD_SSH_KEY"','_',pod['env']])
        pod['ssh'] = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=accept-new','-i',key,'-p',str(pod['port']),'root@'+pod['host']]
    def remote(self, pod, text): return self.call(pod['ssh']+[text])
    def stop(self, pod):
        try:
            self.call(self.guard(pod)+['--stop'], stopping=True, env=dict(os.environ,RUNPOD_DEADLINE_STOP='1'))
            return None
        except Exception as error: return pod['pod_id']+': '+str(error)
    def invocation(self, pod, phase, name, index=0, local=0, setup=False):
        return shlex.join(['env','PHASE='+phase,'RUN_NAME='+name,'WORKERS='+str(self.workers),'WORKER_INDEX='+str(index),'LOCAL_GPU='+str(local),'WORKER_ONLY=1','MODEL_IDS=Qwen/Qwen3-8B','RUNPOD_POD_ID='+pod['pod_id'],'SESSION_DEADLINE='+str(int(self.deadline)),*(['SETUP_ONLY=1'] if setup else []),'bash','scripts/execute_structured_generation_runpod.sh'])
    def setup(self, pod):
        if not pod.get('setup_ready',self.session.get('setup_ready',False)):
            name=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__structured_generation_headroom_pilot'
            self.remote(pod,'cd /root/kv_cache_research && '+self.invocation(pod,'pilot',name,setup=True))
        return self.remote(pod,"/root/structured-generation-env/bin/python -c 'import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in [\"torch\",\"transformers\",\"xgrammar\",\"llguidance\",\"jsonschema\"]},sort_keys=True))'")
    def stage(self, phase):
        name = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'__structured_generation_headroom_'+phase
        active=[]; index=0
        packages=None
        for pod_index,pod in enumerate(self.pods):
            if phase=='pilot' and hasattr(self,'ready'):
                observed=self.ready[pod_index].result()
                if packages is not None and observed!=packages: raise RuntimeError('Pods use different package contracts')
                packages=observed
            for local in range(pod.get('gpu_count',1)):
                marker='/workspace/structured-generation-logs/'+name+'-pipeline-'+str(index)
                wrapped=self.invocation(pod,phase,name,index,local)+'; result=$?; printf "%s\\n" "$result" > '+marker+'.exit; exit "$result"'
                launch='cd /root/kv_cache_research || exit 1; mkdir -p /workspace/structured-generation-logs; nohup bash -c '+shlex.quote(wrapped)+' > '+marker+'.out 2> '+marker+'.err < /dev/null & echo $!'
                pid=int(self.remote(pod,launch).splitlines()[-1]); active.append((pod,index,pid,marker)); self.log('worker_launched',run=name,worker=index,pod=pod['pod_id']); index+=1
        self.log('launched',phase=phase,run=name,workers=self.workers)
        pending=list(active)
        while pending:
            for item in list(pending):
                pod,index,pid,marker=item
                state=self.remote(pod,'if test -f '+marker+'.exit; then cat '+marker+'.exit; elif kill -0 '+str(pid)+' 2>/dev/null; then echo RUNNING; else echo LOST; fi')
                self.log('progress',run=name,worker=index,state=state)
                if state=='0': pending.remove(item)
                elif state!='RUNNING': raise RuntimeError('Worker failed; no retry: '+str(index)+' '+state)
            if pending: time.sleep(min(15,max(0,self.deadline-time.time())))
        staging=self.output_root/('.staging-'+name); staging.mkdir(parents=True,exist_ok=False); sources=[]; provenance=[]
        for pod,index,_,_ in active:
            source='/workspace/structured-generation-workers/'+name+'/worker-'+str(index)
            sealed=self.remote(pod,shlex.join(['sha256sum',source+'/artifact_inventory.json',source+'/SHA256SUMS']))
            self.call(['rsync','-a','-e',shlex.join(pod['ssh'][:-1]),pod['ssh'][-1]+':'+source,str(staging)+'/'])
            local=staging/('worker-'+str(index)); sources.append(local)
            provenance.append(dict(pod_id=pod['pod_id'],host=pod['host'],worker_index=index,remote_source=source,remote_seal_sha256={Path(line.split(maxsplit=1)[1]).name:line.split()[0] for line in sealed.splitlines()}))
            if provenance[-1]['remote_seal_sha256'] != {n:digest(local/n) for n in ['artifact_inventory.json','SHA256SUMS']}:
                raise RuntimeError('Source seal changed during transfer')
        target=self.output_root/name; manifest=verified_merge(target,sources)
        if len(manifest['planned_cells']) != (18 if phase=='pilot' else 144) or {c['system'] for c in manifest['planned_cells']} != SYSTEMS or {c['model'] for c in manifest['planned_cells']} != {'Qwen/Qwen3-8B'}:
            raise RuntimeError('Unexpected three-mode cohort')
        if phase=='full' and any(manifest.get(k)!=self.pilot_contract.get(k) for k in CONTRACT): raise RuntimeError('Full run changed the verified pilot contract')
        self.call([sys.executable,'benchmarking/setup/finalize_headroom_results.py',str(target)])
        self.call([sys.executable,'-m','benchmarking.grammar_headroom.analyze_structured_generation','--run-dir',str(target)])
        if not json.loads((target/'analysis/validation.json').read_text())['passed']: raise RuntimeError('Mac validation failed')
        self.call([sys.executable,'-m','benchmarking.grammar_headroom.three_mode_hardware_report','--run-dir',str(target)])
        (target/'analysis/provenance/transport.json').write_text(json.dumps(provenance,indent=2)+'\n')
        hardware={}
        for path in (target/'raw').glob('*/final.json'):
            row=json.loads(path.read_text()); key=' | '.join([row['gpu'],row['system'],row['phase']])
            hardware.setdefault(key,[]).append(row['timings']['T_request'])
        (target/'analysis/hardware_performance.json').write_text(json.dumps({key:dict(n=len(values),mean_request_seconds=sum(values)/len(values),request_seconds=values) for key,values in hardware.items()},indent=2)+'\n')
        self.log('verified_on_mac',run=name); return target
    def frozen(self, pilot):
        manifest=json.loads((pilot/'run_manifest.json').read_text())
        paths={'benchmarking/grammar_headroom/'+n:h for n,h in manifest['code_hashes'].items()}
        paths.update({'experiments/specs/structured_generation_headroom/manual/'+n:h for n,h in manifest['representation_hashes'].items()})
        tasks=Path('experiments/specs/20261108__schema_stress_24/tasks.json')
        if digest(tasks)!=manifest['source_manifest_sha256']: raise RuntimeError('Original task manifest changed')
        paths[str(tasks)]=manifest['source_manifest_sha256']
        paths.update({t['schema_path']:t['schema_sha256'] for t in json.loads(tasks.read_text())})
        paths.update(self.launch_hashes)
        for pod in self.pods:
            actual=self.remote(pod,'cd /root/kv_cache_research && '+shlex.join(['sha256sum',*paths]))
            if {line.split(maxsplit=1)[1]:line.split()[0] for line in actual.splitlines()}!=paths: raise RuntimeError('Frozen source/input changed on '+pod['pod_id'])
    def run(self):
        old=signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Approved deadline reached')))
        oldterm=signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(RuntimeError('Termination requested')))
        try:
            signal.setitimer(signal.ITIMER_REAL,max(.001,self.deadline-time.time()))
            if len(self.pods)!=2 or len({p['pod_id'] for p in self.pods})!=2 or self.workers not in [2,3]: raise RuntimeError('Expected two approved pods with two or three GPUs')
            self.log('approved_workflow',deadline=self.deadline,workers=self.workers,workflow_sha256=digest(__file__))
            self.launch_hashes={p:digest(p) for p in ['scripts/execute_structured_generation_runpod.sh','experiments/specs/structured_generation_headroom/requirements-smoke.txt','benchmarking/setup/finalize_headroom_results.py']}
            for pod in self.pods: self.connect(pod)
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.ready=[pool.submit(self.setup,pod) for pod in self.pods]
                pilot=self.stage('pilot')
            self.pilot_contract=json.loads((pilot/'run_manifest.json').read_text()); self.frozen(pilot)
            seconds,detail=forecast(pilot,self.workers); self.log('forecast',seconds=seconds,remaining=self.deadline-time.time(),**detail)
            if seconds>self.deadline-time.time()-180: raise RuntimeError('Full projection exceeds approved time; no extension or retry')
            self.frozen(pilot); full=self.stage('full'); self.frozen(pilot); self.log('complete',run=full.name)
        except BaseException as error:
            self.log('blocked',reason=str(error)); raise
        finally:
            signal.setitimer(signal.ITIMER_REAL,0); signal.signal(signal.SIGALRM,old); signal.signal(signal.SIGTERM,oldterm)
            with ThreadPoolExecutor(max_workers=2) as pool: failures=[x for x in pool.map(self.stop,self.pods) if x]
            self.log('stop_all',failures=failures)
            if failures: raise RuntimeError('Guard stop failed: '+str(failures))

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,default=Path('experiments/results')); args=parser.parse_args()
    Pipeline(json.loads(args.session.read_text()),args.output_root).run()

if __name__=='__main__': main()
