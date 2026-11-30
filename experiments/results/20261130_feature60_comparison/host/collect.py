"""Sync frozen-run artifacts, refresh the local site, and stop completed hosts."""
import json,subprocess,time
from pathlib import Path
root=Path('/Users/tejguntuku/TEJ/CS_Independent_Research/kv_cache_research')
output=root/'experiments/results/20261130_feature60_comparison'
hosts=[('a','160.250.71.214',25952,'tj4utje7mook6m','kv_cache.env'),('b','195.26.232.134',34785,'877htdxgwo1ou1','feature60-b.env')]
stopped=set(); deadline=1796054806
while time.time()<deadline+300 and len(stopped)<len(hosts):
    for tag,host,port,pod,env in hosts:
        if tag in stopped:continue
        dest=output/f'pod-{tag}';dest.mkdir(exist_ok=True)
        result=subprocess.run(['rsync','-az','--exclude','source','--exclude','*.tar.gz','--exclude','.pending-*','-e',f'ssh -o ConnectTimeout=15 -p {port}',f'root@{host}:/workspace/feature60/',str(dest)+'/'])
        if result.returncode not in (0,24):
            print('SYNC_UNAVAILABLE',tag,result.returncode,flush=True);continue
        if (dest/'HOST_FINISHED.json').exists() and result.returncode==0:
            args=[str(root/'scripts/runpod_idle_guard.sh'),'--env',str(Path.home()/'.runpod_idle_guard'/env)]
            resolved=subprocess.run(args+['--resolve-ssh'],capture_output=True,text=True)
            if f'RUNPOD_POD_ID={pod}\n' in resolved.stdout:
                result=subprocess.run(args+['--stop'])
                if result.returncode==0:stopped.add(tag);print('SYNCED_AND_STOPPED',tag,pod,flush=True)
    with (output/'host'/'report-refresh.log').open('w') as log:
        subprocess.run(['python3','-m','experiments.analysis.feature60_report'],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    counts={p.parent.name:len(list(p.parent.glob('rep-*/evaluations/*.json'))) for p in output.glob('pod-*/main/*/manifest.json')}
    print('SYNC_PROGRESS',time.strftime('%H:%M:%S'),counts,flush=True)
    if len(stopped)<len(hosts):time.sleep(60)
print('COLLECTOR_ENDED',sorted(stopped),flush=True)
