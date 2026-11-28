"""Mac-only raw sync and incremental scoring, with an independent stop deadline."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from benchmarking.grammar_headroom.journal import atomic_json
from benchmarking.grammar_headroom.stream_analyze import analyze
from benchmarking.grammar_headroom.watch import GUARD


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True)
    ap.add_argument('--stop-at',type=float,required=True);ap.add_argument('--bfcl',type=Path,required=True)
    a=ap.parse_args()
    if not all(c.isalnum() or c in '_-' for c in a.run_id):raise ValueError('Unsafe run ID')
    local=Path('experiments/results')/a.run_id;local.mkdir(parents=True,exist_ok=True)
    tasks={t['task_id']:t for t in json.loads(Path('experiments/data/schema-json-followup/tasks.json').read_text())['tasks']}
    last_count=-1
    while time.time()<a.stop_at:
        try:
            result=subprocess.run(GUARD+['--resolve-ssh'],check=True,capture_output=True,text=True,timeout=40)
            endpoint=dict(line.split('=',1) for line in result.stdout.splitlines() if line.startswith('RUNPOD_'))
            ssh=['ssh','-i',os.environ['RUNPOD_SSH_KEY'],'-p',endpoint['RUNPOD_SSH_PORT'],
                 '-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=10']
            source=f'root@{endpoint["RUNPOD_SSH_HOST"]}:/root/kv_cache_research/experiments/results/{a.run_id}/'
            subprocess.run(['rsync','-az','--partial','--timeout=30','-e',shlex.join(ssh),source,str(local)+'/'],check=True,timeout=90)
            count=len(list(local.glob('*/attempts/*/final.sha256')))
            if count!=last_count:
                summary=analyze(local,tasks,a.bfcl)
                atomic_json(local/'latest.json',summary)
                last_count=count
                print('SYNC_SCORED',time.strftime('%FT%TZ',time.gmtime()),count,flush=True)
            if (local/'session_finished.json').exists():
                subprocess.run(GUARD+['--stop'],check=True,timeout=300)
                print('SESSION_DELIVERED_AND_STOPPED',flush=True)
                return
        except (subprocess.SubprocessError,OSError,ValueError,KeyError) as error:
            print('SYNC_RETRY',str(error),flush=True)
        time.sleep(min(45,max(0,a.stop_at-time.time())))
    subprocess.run(GUARD+['--stop'],env={**os.environ,'RUNPOD_DEADLINE_STOP':'1'},check=True,timeout=120)
    print('DEADLINE_STOP',flush=True)


if __name__=='__main__':main()
