"""Monitor the authorized Dec 9 two-Qwen run; maintained guard owns pod stops."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/results/schemamason-qwen-final-20261209'
REMOTE = '/workspace/schemamason-final-token/results'
PODS = json.loads((RUN / 'pods.json').read_text())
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
 cells=len(list((p/'full').glob('**/result.json'))),
 log_tail=(p/'worker.log').read_text()[-1200:] if (p/'worker.log').exists() else 'waiting')))
""" % REMOTE
    return json.loads(ssh(pod, 'python -c ' + shlex.quote(code)))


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
                if states[key]['exit'] is not None:
                    stop(pod)
                    stopped.add(key)
            except Exception as exc:
                states.setdefault(key, {})['monitor_error'] = str(exc)[-1500:]
        if not released and len(states) == len(PODS) and all(
                s.get('smoke') and s['smoke'].get('passed') and not s.get('exit')
                and not s.get('monitor_error') for s in states.values()):
            for pod in PODS:
                ssh(pod, 'touch ' + REMOTE + '/RELEASE_FULL_RUN')
            released = True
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
                        + repr(progress) + '. Detail: schemamason-qwen-final-20261209/live-status.json.\n')
            previous = summary
        if time.time() > max(p['stop_at'] for p in PODS) + 120:
            # Deadline guards stop even if SSH/sync cannot complete. Leave disks for recovery.
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
