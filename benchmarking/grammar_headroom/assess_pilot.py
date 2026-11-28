"""Read verified pilot artifacts locally; gate functionality and estimate core cost."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def assess(root):
    checks=[];estimate=0;models=0;interruptions=[]
    study_path=root.parent/'study.json'
    study=json.loads(study_path.read_text()) if study_path.exists() else None
    for folder in sorted(root.glob('Qwen*')):
        if not folder.is_dir():continue
        manifest=json.loads((folder/'manifest.json').read_text());cohort=manifest['cohort'];models+=1
        smoke=json.loads((folder/'smoke.json').read_text()) if (folder/'smoke.json').exists() else {}
        checks.append((folder.name+' smoke',smoke.get('passed') is True))
        timings={}
        for path in folder.glob('*.json.gz'):
            data=path.read_bytes();assert hashlib.sha256(data).hexdigest()==path.with_suffix('.gz.sha256').read_text().strip()
            raw=json.loads(gzip.decompress(data))
            if raw.get('reused_from'):
                source=folder/(raw['reused_from']+'.json.gz');content=source.read_bytes()
                assert hashlib.sha256(content).hexdigest()==source.with_suffix('.gz.sha256').read_text().strip()
                ref=json.loads(gzip.decompress(content));raw={**ref,**raw}
            checks.append((folder.name+' '+raw['run_id']+' valid termination record',raw['finish_reason'] in ('eos','deadline')))
            if raw['finish_reason']!='eos':
                interruptions.append({'model':folder.name,'run_id':raw['run_id'],'finish_reason':raw['finish_reason']})
            if raw['policy']!='full_kv' and raw['task_index']==1:
                checks.append((folder.name+' '+raw['policy']+' actual decode eviction',any(s['evictions'] for s in raw.get('steps',[])[1:])))
            checks.append((folder.name+' '+raw['run_id']+' intact token trace',len(raw.get('output_ids',[]))==sum(s['token_id'] is not None for s in raw.get('steps',[]))))
            # A timed-out pilot is not a completion-time estimate. Reserve the
            # full core long-case deadline for it, rather than extrapolate EOS.
            timings[(raw['task_index'],raw['policy'])]=420 if raw['finish_reason']=='deadline' else raw.get('elapsed_seconds',0)
        checks.append((folder.name+' six cells',len(timings)==6))
        # Use actual core bands and their time allowances; no reuse credit.
        bands=[t['band'] for t in study['tasks'] if t['cohort']=='core'] if study else ['short']*2+['long']*6
        limits=study['case_seconds_by_band'] if study else {'short':420,'long':420}
        for band in bands:
            idx=0 if band=='short' else 1
            estimate+=sum(weight*min(limits[band],timings.get((idx,p),0)) for p,weight in [('full_kv',1),('fifo',2),('h2o',2)])
    checks.append(('all three models',models==3))
    return {'functionality_passed':all(ok for _,ok in checks),'checks':[{'check':name,'passed':ok} for name,ok in checks],
            'core_compute_seconds_estimate':estimate,'core_compute_seconds_with_30pct_margin':estimate*1.3,
            'interruptions':interruptions,'all_outputs_completed':not interruptions,
            'caveat':'Only two pilot tasks/model. Medium approximated by long, capped at its case allowance. Deadline cases reserve the full core case allowance, not an estimated EOS time. Add loading/setup/sync costs; the estimate does not guarantee scorable outputs.'}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pilot-dir',type=Path,required=True);a=ap.parse_args();r=assess(a.pilot_dir)
    (a.pilot_dir/'assessment.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
