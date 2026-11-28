"""Mac coordinator: pilot gate, main launch, raw delivery, then stop and score."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from benchmarking.grammar_headroom.journal import Journal, atomic_json
from benchmarking.grammar_headroom.stream_analyze import analyze
from benchmarking.grammar_headroom.watch import GUARD


def pilot_gate(root):
    checks = []
    for name in ('qwen14', 'mistral24'):
        block = root / ('pilot_' + name)
        smoke = json.loads((block / 'smoke.json').read_text())
        records = Journal(block / 'attempts').records()
        if len(records) != 3 or not smoke['native_equivalence']:
            raise ValueError('Pilot count or greedy equivalence failed')
        for record in records:
            c = record['condition']
            if record['completion'] != 'complete' or c['policy'] != 'full_kv' or c['retention'] != 1 or c['constraint_engine'] != 'none':
                raise ValueError('Pilot completion or configuration failed')
            with gzip.open(block / 'attempts' / record['attempt_id'] / record['trace_file'], 'rt') as stream:
                if any(json.loads(line)['evictions'] for line in stream):
                    raise ValueError('Unexpected pilot eviction')
        checks.append(dict(model=name,complete=len(records),native_equivalence=True,zero_eviction=True))
    return dict(passed=True,checks=checks,time=time.time())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args()
    root=a.run;session=json.loads((root/'session.json').read_text())
    import fcntl
    lock=(root/'coordinator.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def endpoint():
        data=subprocess.check_output(GUARD+['--resolve-ssh'],text=True,timeout=40)
        env=dict(l.split('=',1) for l in data.splitlines() if l.startswith('RUNPOD_'))
        if env['RUNPOD_POD_ID']!=session['pod_id']:raise ValueError('Unexpected pod')
        return ['ssh','-i',str(Path.home()/'.ssh/id_ed25519'),'-p',env['RUNPOD_SSH_PORT'],'-o','ConnectTimeout=15'], 'root@'+env['RUNPOD_SSH_HOST']
    def sync():
        ssh,host=endpoint()
        subprocess.run(['rsync','-az','--partial','--timeout=40','--exclude=session.json','--exclude=coordinator.*','-e',shlex.join(ssh),host+':/root/kv_cache_research/'+str(root)+'/',str(root)+'/'],check=True,timeout=120)
    def launch(phase):
        ssh,host=endpoint();deadline=session['generation_stop'] if phase=='main' else min(session['generation_stop'],time.time()+1800)
        command=f'cd /root/kv_cache_research; nohup bash {shlex.quote(str(root / "remote-stage.sh"))} {phase} {int(deadline)} > {shlex.quote(str(root / (phase+".log")))} 2>&1 < /dev/null &'
        subprocess.run(ssh+[host,command],check=True,timeout=30)
        session['stage']=phase;atomic_json(root/'session.json',session);print('LAUNCHED',phase,flush=True)
    stopped=False
    try:
        if session['stage'] not in ('pilot','main'):launch('pilot')
        phase=session['stage'];last=-1
        while time.time()<session['watcher_stop']:
            try:sync()
            except (subprocess.SubprocessError,OSError) as error:
                print('SYNC_RETRY',type(error).__name__,flush=True);time.sleep(15);continue
            count=len(list(root.glob('*/attempts/*/final.sha256')))
            if count!=last:print('SYNCED',count,time.time(),flush=True);last=count
            marker=root/(phase+'-exit.json')
            if marker.exists():
                if json.loads(marker.read_text())['exit_code']!=0:raise RuntimeError(phase+' worker failed')
                if phase=='pilot':
                    atomic_json(root/'pilot-gate.json',pilot_gate(root));print('PILOT_PASSED',flush=True)
                    launch('main');phase='main';continue
                break
            time.sleep(30)
        sync()
        records=[record for directory in root.glob('*/attempts') for record in Journal(directory).records()]
        atomic_json(root/'delivery-verification.json',dict(sealed_attempts=len(records),time=time.time()))
        subprocess.run(GUARD+['--stop'],check=True,timeout=300);stopped=True
        session['stage']='local_analysis';atomic_json(root/'session.json',session)
        tasks={t['task_id']:t for t in json.loads(Path('experiments/data/schema-json-followup/tasks.json').read_text())['tasks']}
        atomic_json(root/'latest.json',analyze(root,tasks,Path('/tmp/schema-followup-bfcl')))
        subprocess.run([sys.executable,'-m','benchmarking.grammar_headroom.rescore_fences','--root',str(root),'--bfcl','/tmp/schema-followup-bfcl'],check=True)
        session['stage']='delivered';atomic_json(root/'session.json',session);print('DELIVERED_AND_STOPPED',flush=True)
    except Exception as error:
        atomic_json(root/'coordinator_failed.json',dict(error=str(error),time=time.time()))
        raise
    finally:
        if not stopped:
            subprocess.run(GUARD+['--stop'],env={**os.environ,'RUNPOD_DEADLINE_STOP':'1'},timeout=120)


if __name__=='__main__':main()
