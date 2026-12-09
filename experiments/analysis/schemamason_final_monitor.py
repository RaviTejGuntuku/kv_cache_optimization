"""Monitor this explicit four-pod session; lifecycle actions use the maintained guard."""
import concurrent.futures,json,shlex,subprocess,time,hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'experiments/results/schemamason-final-token-20261209'
REMOTE='/workspace/schemamason-final-token/results'
GUARD=ROOT/'scripts/runpod_idle_guard.sh'
PODS=json.loads((RUN/'pods.json').read_text())

def guard(p,*args):
 return subprocess.run([str(GUARD),'--env',p['guard_profile'],*args],text=True,capture_output=True,cwd=ROOT)
def connection(p):
 r=guard(p,'--resolve-ssh')
 if r.returncode:raise RuntimeError(r.stderr.strip())
 fields=dict(line.split('=',1) for line in r.stdout.splitlines() if '=' in line)
 if fields['RUNPOD_POD_ID']!=p['pod_id']:raise RuntimeError('POD_ID_MISMATCH')
 key=subprocess.check_output(['bash','-c','source "$1"; printf "%s" "$RUNPOD_SSH_KEY"','bash',p['guard_profile']],text=True)
 return ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=accept-new','-i',key,'-p',fields['RUNPOD_SSH_PORT'],'root@'+fields['RUNPOD_SSH_HOST']]
def remote(p,command):
 return subprocess.run(connection(p)+[command],text=True,capture_output=True,timeout=180)
def destination(p):return RUN/'raw'/p['model']/p['pod_id']/'__remote_paths'/REMOTE.lstrip('/')
def sync(p):
 ssh=connection(p);dest=destination(p);dest.mkdir(parents=True,exist_ok=True)
 r=subprocess.run(['rsync','-az','--no-owner','--no-group','-e',shlex.join(ssh[:-1]),ssh[-1]+':'+REMOTE+'/',str(dest)+'/'],capture_output=True,text=True,timeout=180)
 if r.returncode:raise RuntimeError(r.stderr[-1000:])
 return dest
def snapshot(p):
 try:
  dest=sync(p);exitfile=dest/'worker.exit.json';smoke=dest/'smoke/smoke-checks.json'
  rows=list((dest/'full/evaluations').glob('*/result.json'))
  return dict(model=p['model'],pod_id=p['pod_id'],completed_cells=len(rows),smoke=json.loads(smoke.read_text())['passed'] if smoke.exists() else None,worker_exit=json.loads(exitfile.read_text()) if exitfile.exists() else None,last_log=(dest/'worker.log').read_text(errors='replace')[-500:] if (dest/'worker.log').exists() else '',local_results=str(dest))
 except Exception as e:return dict(model=p['model'],pod_id=p['pod_id'],error=str(e))
def stop(p):
 # Hash closed raw files before stopping. The guard separately verifies its sync.
 r=remote(p,"cd "+REMOTE+" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS")
 if r.returncode:raise RuntimeError('RAW_HASH_FAILED: '+r.stderr)
 dest=sync(p)
 verified=0
 for line in (dest/'SHA256SUMS').read_text().splitlines():
  digest,name=line.split('  ',1)
  if hashlib.sha256((dest/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('RAW_HASH_MISMATCH: '+name)
  verified+=1
 r=guard(p,'--stop');(RUN/(p['model']+'-stop.log')).write_text(r.stdout+r.stderr)
 if r.returncode:raise RuntimeError('GUARD_STOP_FAILED: '+r.stderr[-1000:])
 check=guard(p,'--resolve-ssh');confirmed=('status=EXITED' in check.stderr and p['pod_id'] in check.stderr)
 record=dict(pod_id=p['pod_id'],sha256_verified_files=verified,confirmed_stopped=confirmed,checked_at=time.time(),guard_response=check.stdout+check.stderr)
 (RUN/(p['model']+'-stop.json')).write_text(json.dumps(record,indent=2)+'\n')
 if not confirmed:raise RuntimeError('STOP_NOT_YET_CONFIRMED')
 return record

def main():
 stopped={};released=(RUN/'release.json').exists()
 for p in PODS:
  record=RUN/(p['model']+'-stop.json')
  if record.exists():
   data=json.loads(record.read_text())
   if data.get('confirmed_stopped'):stopped[p['model']]=data
 while len(stopped)<len(PODS):
  active=[p for p in PODS if p['model'] not in stopped]
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(snapshot,active))
  (RUN/'live-status.json').write_text(json.dumps(dict(updated_at=time.time(),released=released,rows=rows,stopped=stopped),indent=2)+'\n')
  status=ROOT/'experiments/results/schemamason-runpod-status.md'
  marker='\n<!-- final-token-live -->\n'
  body=status.read_text().split(marker)[0]
  lines=['## Final token-policy live monitor','', 'Updated UTC: '+time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()),'', '| Model | Pod | Completed cells | Smoke passed | Stopped |','|---|---|---|---|---|']
  for p in PODS:
   row=next((r for r in rows if r['model']==p['model']),{})
   lines.append('| '+p['model']+' | '+p['pod_id']+' | '+str(row.get('completed_cells','see synced results'))+' / 240 | '+str(row.get('smoke','see synced results'))+' | '+str(stopped.get(p['model'],{}).get('confirmed_stopped',False))+' |')
  lines+=['','Full-run released: '+str(released)+'. Raw paths and any polling blockers: `schemamason-final-token-20261209/live-status.json`.']
  status.write_text(body+marker+'\n'.join(lines)+'\n')
  print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),[(r['model'],r.get('smoke'),r.get('completed_cells'),bool(r.get('worker_exit')),r.get('error','')) for r in rows],flush=True)
  # Never release on a missing/failed smoke or a prematurely exited worker.
  if not released and len(rows)==4 and all(r.get('smoke') is True and not r.get('worker_exit') for r in rows):
   for p in PODS:
    r=remote(p,'touch '+REMOTE+'/RELEASE_FULL_RUN')
    if r.returncode:raise RuntimeError('RELEASE_FAILED: '+r.stderr)
   released=True
   (RUN/'release.json').write_text(json.dumps(dict(released_at=time.time(),gate='four synced GPU smoke checks passed'))+'\n')
  for p in active:
   row=next(r for r in rows if r['model']==p['model'])
   if 'status=EXITED' in row.get('error','') and p['pod_id'] in row['error']:
    record=dict(pod_id=p['pod_id'],confirmed_stopped=True,checked_at=time.time(),note='Stopped endpoint observed; verify prior sync records. Deadline-stopped disks retain unsynced artifacts.')
    previous=RUN/(p['model']+'-stop.json')
    if previous.exists():record={**json.loads(previous.read_text()),**record}
    previous.write_text(json.dumps(record,indent=2)+'\n');stopped[p['model']]=record
   elif row.get('worker_exit'):
    try:stopped[p['model']]=stop(p)
    except Exception as e:print('STOP_CHECK',p['model'],repr(e),flush=True)
  # A failed smoke blocks the full run. Stop waiting peers rather than bill idle time.
  if not released and stopped:
   for p in PODS:
    if p['model'] not in stopped:
     r=remote(p,'test ! -e '+REMOTE+'/worker.pid || kill -TERM -- -$(cat '+REMOTE+'/worker.pid) 2>/dev/null || kill -TERM $(cat '+REMOTE+'/worker.pid) 2>/dev/null || true')
     # Guard sync/stop retains disk even if active setup prevents hash verification.
     r=guard(p,'--stop');(RUN/(p['model']+'-aborted-stop.log')).write_text(r.stdout+r.stderr)
   raise RuntimeError('PRE_FULL_GATE_FAILED; peers stopped through lifecycle guard; inspect retained evidence')
  if len(stopped)<len(PODS):time.sleep(30)
 (RUN/'monitor-completed.json').write_text(json.dumps(stopped,indent=2)+'\n')
 status=ROOT/'experiments/results/schemamason-runpod-status.md'
 status.write_text(status.read_text()+'\nFinal monitor: all four pod stops confirmed. Verification records: `schemamason-final-token-20261209/*-stop.json`. Inspect each record for SHA256 verification versus deadline-stop recovery requirements.\n')
if __name__=='__main__':main()
