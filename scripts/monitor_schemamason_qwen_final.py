"""Monitor the authorized Dec 9 two-Qwen run; maintained guard owns pod stops."""
import hashlib
import base64
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get('SCHEMAMASON_RUN_ROOT', ROOT / 'experiments/results/schemamason-qwen-final-20261209'))
PODS = json.loads((RUN / 'pods.json').read_text())
REMOTE = PODS[0].get('remote_results', '/workspace/schemamason-final-token/results')
assert all(p.get('remote_results', REMOTE) == REMOTE for p in PODS)
KEY = str(Path.home() / '.ssh/id_ed25519')


def command(args, timeout=90):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=timeout)


def ssh(pod, script):
    return command(['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                    '-p', str(pod['port']), 'root@' + pod['host'], script])


def snapshot(pod):
    code = """
import json
from pathlib import Path
p=Path(%r)
def read(name):
 f=p/name
 return json.loads(f.read_text()) if f.exists() else None
print(json.dumps(dict(smoke=read('smoke/smoke-checks.json'),exit=read('worker.exit.json'),
 preparation_pilot=read('preparation-pilot.json'),
 released=(p/'RELEASE_FULL_RUN').exists(),
 cells=len(list((p/'full').glob('**/result.json')))+len(list((p/'pilot/evaluations').glob('*/result.json'))),
 pilot_cells=len(list((p/'pilot/evaluations').glob('*/result.json'))),
 log_tail=(p/'worker.log').read_text()[-1200:] if (p/'worker.log').exists() else 'waiting')))
""" % REMOTE
    return json.loads(ssh(pod, 'python -c ' + shlex.quote(code)))


def extend_waiting_worker(pod):
    """Keep completed smoke; replace only its idle shell with the new deadline."""
    runner = base64.b64encode((ROOT / 'scripts/run_schemamason_final_token.sh').read_bytes()).decode()
    code = r"""
import base64,json,os,signal,subprocess,time
from pathlib import Path
root=Path('/workspace/schemamason-final-token/source'); results=Path(%r)
assert not (results/'RELEASE_FULL_RUN').exists() and not (results/'full').exists()
assert json.loads((results/'smoke/smoke-checks.json').read_text())['passed'] is True
workers=[]
for path in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  args=path.read_bytes().split(b'\0'); args=[a.decode() for a in args if a]
  if len(args)>4 and args[:2]==['bash','scripts/run_schemamason_final_token.sh']:
   workers.append((int(path.parent.name),args))
 except (FileNotFoundError,ProcessLookupError): pass
assert len(workers)==1,workers
pid,args=workers[0]
if int(args[3])==%d:
 print('deadline already current'); raise SystemExit(0)
for path in Path('/proc').glob('[0-9]*/status'):
 try:
  status=path.read_text()
  if '\nPPid:\t'+str(pid)+'\n' in status:
   child=(path.parent/'cmdline').read_bytes().split(b'\0')[0]
   assert child in (b'sleep',b''),('worker still completing smoke',child)
 except (FileNotFoundError,ProcessLookupError): pass
replacement=root/'scripts/run_schemamason_final_token.sh.new'
replacement.write_bytes(base64.b64decode(%r))
replacement.replace(root/'scripts/run_schemamason_final_token.sh')
os.kill(pid,signal.SIGKILL)
args[3]=str(%d)
env=dict(os.environ,SCHEMAMASON_RESUME_AFTER_SMOKE='1')
with (results/'worker.log').open('a') as log:
 new=subprocess.Popen(args,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(results/'worker-extension.json').write_text(json.dumps(dict(old_pid=pid,new_pid=new.pid,deadline=int(args[3]),at=time.time(),smoke_repeated=False)))
print('updated waiting worker',new.pid)
""" % (REMOTE, pod['worker_deadline'], runner, pod['worker_deadline'])
    ssh(pod, 'python -c ' + shlex.quote(code))


def sync(pod, final=False):
    if final:
        code = """
import hashlib,json
from pathlib import Path
p=Path(%r)
records={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest()
 for f in p.rglob('*') if f.is_file() and f.name!='SHA256.json'}
(p/'SHA256.json').write_text(json.dumps(records,sort_keys=True))
""" % REMOTE
        ssh(pod, 'python -c ' + shlex.quote(code))
    target = RUN / 'raw' / pod['key']
    target.mkdir(parents=True, exist_ok=True)
    command(['rsync', '-az', '--partial', '-e',
             shlex.join(['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-p', str(pod['port'])]),
             'root@' + pod['host'] + ':' + REMOTE + '/', str(target) + '/'], timeout=180)
    if final:
        records = json.loads((target / 'SHA256.json').read_text())
        bad = [name for name, digest in records.items()
               if not (target / name).is_file() or hashlib.sha256((target / name).read_bytes()).hexdigest() != digest]
        result = dict(verified=not bad, files=len(records), mismatches=bad)
        (RUN / (pod['key'] + '-verification.json')).write_text(json.dumps(result, indent=2))
        if bad:
            raise RuntimeError('Raw artifact hash mismatch: ' + repr(bad))


def stop(pod):
    guard = [str(ROOT / 'scripts/runpod_idle_guard.sh'), '--env', pod['guard_profile'], '--stop']
    command(guard, timeout=240)
    # Read API state after the maintained guard's reversible stop, without exposing credentials.
    response = command(['bash', '-c', 'source "$1"; curl -fsS --max-time 20 -H "Authorization: Bearer $RUNPOD_API_KEY" "https://api.runpod.io/v2/pods/$2"',
                        '_', pod['guard_profile'], pod['pod_id']])
    data = json.loads(response)
    data = data.get('pod', data)
    result = dict(pod_id=pod['pod_id'], status=data.get('status'), checked_at=time.time())
    (RUN / (pod['key'] + '-stop.json')).write_text(json.dumps(result, indent=2))
    if result['status'] != 'EXITED':
        raise RuntimeError('Stop not yet confirmed: ' + repr(result))


def main():
    released = False
    stopped = set()
    previous = None
    while len(stopped) < len(PODS):
        states = {}
        for pod in PODS:
            key = pod['key']
            if key in stopped:
                continue
            try:
                states[key] = snapshot(pod)
                sync(pod, final=states[key]['exit'] is not None)
                if not states[key].get('released') and states[key].get('smoke', {}) and states[key]['smoke'].get('passed') and not states[key]['exit']:
                    if pod['worker_deadline'] is not None:
                        extend_waiting_worker(pod)
                    pilot_passed = not pod.get('require_preparation_pilot') or (states[key].get('preparation_pilot') or {}).get('passed')
                    if not (RUN / 'HOLD_FULL_RUN').exists() and pilot_passed:
                        ssh(pod, 'touch ' + REMOTE + '/RELEASE_FULL_RUN')
                        states[key]['released'] = True
                if not (RUN / 'AUTOMATIC_STOPS_DISABLED').exists() and states[key]['exit'] is not None and states[key]['exit'].get('exit_code') == 0 and states[key]['exit'].get('stage') == 'complete':
                    stop(pod)
                    stopped.add(key)
            except Exception as exc:
                states.setdefault(key, {})['monitor_error'] = str(exc)[-1500:]
        released = all(p['key'] in stopped or states.get(p['key'], {}).get('released') for p in PODS)
        state = dict(updated_at=time.time(), released=released, confirmed_stopped=sorted(stopped), models=states)
        (RUN / 'live-status.json').write_text(json.dumps(state, indent=2))
        print(json.dumps(state), flush=True)
        progress = [(p['key'], states.get(p['key'], {}).get('cells'), p['key'] in stopped,
                     bool(states.get(p['key'], {}).get('monitor_error'))) for p in PODS]
        summary = repr((released, progress))
        if summary != previous:
            with (ROOT / 'experiments/results/schemamason-runpod-status.md').open('a') as f:
                f.write('\nMonitor ' + time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                        + ': full release=' + str(released) + '; (model, cells, confirmed stopped, monitor error)='
                        + repr(progress) + '. Detail: ' + RUN.name + '/live-status.json.\n')
            previous = summary
        if not (RUN / 'AUTOMATIC_STOPS_DISABLED').exists() and time.time() > max(p['stop_at'] for p in PODS) + 120:
            # Deadline guards stop even if SSH/sync cannot complete. Leave disks for recovery.
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
