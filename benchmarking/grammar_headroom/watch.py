"""Mac-side incremental sync/verification/export. Uses the maintained guard for stopping."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

GUARD=['scripts/runpod_idle_guard.sh','--env','/Users/tejguntuku/.runpod_idle_guard/kv_cache.env']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);ap.add_argument('--stop-at',type=float,required=True);args=ap.parse_args()
    if not all(c.isalnum() or c in '_-' for c in args.run_id):raise ValueError('Unsafe run ID')
    local=Path('experiments/results')/args.run_id
    data=local/'analysis';key=os.environ['RUNPOD_SSH_KEY'];last_count=-1
    while time.time()<args.stop_at:
        try:
            resolved=subprocess.run(GUARD+['--resolve-ssh'],check=True,capture_output=True,text=True,timeout=40)
            endpoint=dict(line.split('=',1) for line in resolved.stdout.splitlines() if line.startswith('RUNPOD_'))
            ssh=['ssh','-i',key,'-p',endpoint['RUNPOD_SSH_PORT'],'-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=10']
            remote='root@'+endpoint['RUNPOD_SSH_HOST']
            src=f'{remote}:/workspace/headroom_results/{args.run_id}'
            # Pull complete raw directory into the results parent. Never delete local analysis.
            subprocess.run(['rsync','-az','--partial','--timeout=30','-e',shlex.join(ssh),src,'experiments/results/'],check=True,timeout=90)
            if (local/'manifest.json').exists():
                count=len(list(local.glob('*.json.gz.sha256')))
                if count!=last_count:
                    subprocess.run([sys.executable,'-m','benchmarking.grammar_headroom.analyze','--run-dir',str(local),'--output',str(data),'--schema-grammar'],check=True,timeout=180)
                    last_count=count
            if (local/'done.json').exists():
                print('STUDY complete; verified raw cases on laptop; stopping pod',flush=True)
                subprocess.run(GUARD+['--stop'],check=True,timeout=180)
                return
        except (subprocess.SubprocessError,OSError,ValueError) as e:print('SYNC retry',str(e),flush=True)
        time.sleep(min(60,max(0,args.stop_at-time.time())))
    print('SESSION deadline: stopping pod, retaining any unsynced disk data',flush=True)
    subprocess.run(GUARD+['--stop'],env={**os.environ,'RUNPOD_DEADLINE_STOP':'1'},check=True,timeout=60)

if __name__=='__main__':main()
