"""Sync this authorized demo's raw runs; never stop its pod automatically."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/results/schemamason-live-demo-20261209'
POD = json.loads((RUN / 'pod.json').read_text())
SSH = ['ssh', '-i', str(Path.home()/'.ssh/id_ed25519'), '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=10', '-p', str(POD['port'])]
REMOTE = '/workspace/schemamason-live-demo/results'


def ensure_tunnel():
    """Recover a disconnected local tunnel without restarting GPU inference."""
    pid_file = RUN/'tunnel.pid'
    if pid_file.exists():
        pid = int(pid_file.read_text())
        try:
            finished, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            finished = 0  # The original tunnel may have a different parent.
        try:
            if not finished:
                os.kill(pid, 0)
                return
        except ProcessLookupError:
            pass
    with (RUN/'tunnel.log').open('a') as log:
        process = subprocess.Popen(SSH + ['-N', '-o', 'ExitOnForwardFailure=yes',
            '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3',
            '-L', '127.0.0.1:8788:127.0.0.1:8788', 'root@'+POD['host']],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    pid_file.write_text(str(process.pid)+'\n')


while True:
    status = dict(updated_at=time.time(), pod_id=POD['pod_id'], guard_enabled=False)
    try:
        ensure_tunnel()
        code = """
from pathlib import Path
import hashlib,json
root=Path(%r)
for folder in root.glob('server-*/runs/*'):
 events=folder/'events.jsonl'
 if not events.exists():continue
 lines=events.read_text().splitlines()
 if not lines or json.loads(lines[-1]).get('event')!='done':continue
 inventory=folder/'SHA256.json'
 if inventory.exists():continue
 inventory.write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file() and p!=inventory},sort_keys=True))
""" % REMOTE
        subprocess.run(SSH + ['root@'+POD['host'], 'python -c '+shlex.quote(code)], check=True, capture_output=True, timeout=40)
        target = RUN/'raw'
        target.mkdir(exist_ok=True)
        subprocess.run(['rsync', '-rz', '--partial', '-e', shlex.join(SSH),
                        'root@'+POD['host']+':'+REMOTE+'/', str(target)+'/'], check=True, capture_output=True, timeout=120)
        verified = []
        for inventory in target.glob('server-*/runs/*/SHA256.json'):
            records = json.loads(inventory.read_text())
            if all((inventory.parent/name).is_file() and hashlib.sha256((inventory.parent/name).read_bytes()).hexdigest()==digest for name,digest in records.items()):
                verified.append(inventory.parent.name)
            else:
                raise RuntimeError('Hash mismatch: '+str(inventory))
        status['verified_runs'] = verified
    except Exception as exc:
        status['error'] = str(exc)[-1000:]
    (RUN/'sync-status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status), flush=True)
    time.sleep(30)
