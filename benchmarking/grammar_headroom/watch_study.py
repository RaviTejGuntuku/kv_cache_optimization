"""Sync a multi-model phase to the Mac; export only locally verified raw artifacts."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from benchmarking.grammar_headroom.watch import GUARD


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);ap.add_argument('--phase',choices=['pilot','core','extension'],required=True)
    ap.add_argument('--stop-at',type=float,required=True)
    ap.add_argument('--export-timeout',type=float,default=1800,help='Local trace export allowance in seconds; does not extend the GPU deadline.')
    ap.add_argument('--stop-on-complete',action='store_true');a=ap.parse_args()
    if not all(c.isalnum() or c in '_-' for c in a.run_id):raise ValueError('Unsafe run ID')
    local=Path('experiments/results')/a.run_id;local.mkdir(parents=True,exist_ok=True)
    last=-1;exporter=None;export_count=-1;export_started=0
    while time.time()<a.stop_at:
        try:
            result=subprocess.run(GUARD+['--resolve-ssh'],check=True,capture_output=True,text=True,timeout=40)
            endpoint=dict(line.split('=',1) for line in result.stdout.splitlines() if line.startswith('RUNPOD_'))
            ssh=['ssh','-i',os.environ['RUNPOD_SSH_KEY'],'-p',endpoint['RUNPOD_SSH_PORT'],'-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=10']
            src=f'root@{endpoint["RUNPOD_SSH_HOST"]}:/root/kv_cache_research/experiments/results/{a.run_id}/'
            subprocess.run(['rsync','-az','--partial','--timeout=30','-e',shlex.join(ssh),src,str(local)+'/'],check=True,timeout=120)
            phase=local/a.phase;count=len(list(phase.glob('Qwen*/*.json.gz.sha256')))
            if exporter is not None:
                status=exporter.poll()
                if status is not None:
                    if status==0:last=export_count
                    else:print('EXPORT_RETRY exit',status,flush=True)
                    exporter=None
                elif time.time()-export_started>a.export_timeout:
                    exporter.kill();exporter.wait();exporter=None
                    print('EXPORT_RETRY exceeded',a.export_timeout,'seconds',flush=True)
            if exporter is None and count!=last:
                exporter=subprocess.Popen([sys.executable,'-m','benchmarking.grammar_headroom.export_study','--run-dir',str(phase),'--output',str(phase/'analysis')])
                export_count=count;export_started=time.time()
            if (phase/'phase_finished.json').exists() and exporter is None and last==count:
                print('PHASE_SYNCED',a.phase,count,'records',flush=True)
                if a.stop_on_complete:subprocess.run(GUARD+['--stop'],check=True,timeout=300)
                return
        except (subprocess.SubprocessError,OSError,ValueError,KeyError) as e:print('SYNC_RETRY',str(e),flush=True)
        time.sleep(min(60,max(0,a.stop_at-time.time())))
    if exporter is not None and exporter.poll() is None:
        exporter.kill();exporter.wait()
    subprocess.run(GUARD+['--stop'],env={**os.environ,'RUNPOD_DEADLINE_STOP':'1'},check=True,timeout=60)

if __name__=='__main__':main()
