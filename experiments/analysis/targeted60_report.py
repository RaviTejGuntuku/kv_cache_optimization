"""Analyze only synced raw outputs; preserve original GPU scores and timings."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from collections import Counter,defaultdict
from pathlib import Path
from implementation.run_semantic_tasks import parse_json
from implementation.prepared_schema import artifact_json
from implementation.targeted_semantic_scoring import score


def report(root):
    tasks={t['id']:t for t in json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']}
    rows=[];counts=defaultdict(Counter);semantic=defaultdict(Counter);details=[]
    incident_path=root/'launch_incident.json'
    windows=json.loads(incident_path.read_text()).get('affected',[]) if incident_path.exists() else []
    for path in sorted(root.glob('shard-*/rep-*/evaluations/*.json')):
        r=json.loads(path.read_text());t=r.get('timing',{});derived={'status':'unscored','passed':None}
        if r.get('status') in ('valid_completion','schema_invalid'):
            try:derived=score(tasks[r['id']],parse_json(r['output']))
            except Exception as e:derived={'status':'unscored','passed':None,'reason':str(e)}
        key=f"{r['system']} / {r['condition']}";counts[key][r['status']]+=1;semantic[key][derived['status']]+=1
        row=dict(task=r['id'],stratum=tasks[r['id']]['stratum'],system=r['system'],condition=r['condition'],repetition=r['repetition'],shard=int(path.parents[2].name.split('-')[1]),status=r['status'],semantic_status=derived['status'],joint_valid=r.get('schema_valid') is True and derived['passed'] is True,output_latency_seconds=t.get('output_latency_seconds'),compilation_linking_seconds=t.get('schema_preparation_seconds'),initialization_seconds=t.get('initialization_seconds'),generation_seconds=t.get('generation_seconds'),validation_seconds=t.get('validation_seconds'),generated_tokens=r.get('generated_tokens'),hole_calls=len(r.get('calls',[])) if r['system']=='ours' else None,cpu_peak_rss_bytes=r.get('cpu_memory',{}).get('sampled_peak_summed_rss_bytes'),gpu_peak_allocated_bytes=r.get('gpu_memory',{}).get('peak_allocated_bytes'),source=str(path.relative_to(root)))
        start_path=path.parent.parent/'started'/path.name
        overlap=False
        if start_path.exists():
            start=json.loads(start_path.read_text())['started_at']
            end=start+t.get('validated_request_seconds',t.get('resident_request_seconds',0))
            start-=t.get('schema_preparation_seconds',0)
            for window in windows:
                a=datetime.fromisoformat(window['start_utc'].replace('Z','+00:00')).timestamp()-30
                b=datetime.fromisoformat(window['end_utc'].replace('Z','+00:00')).timestamp()+30
                overlap |= int(path.parents[2].name.split('-')[1])==window['shard'] and start<=b and end>=a
        row['timing_excluded_launch_overlap']=overlap
        rows.append(row);details.append(dict(source=row['source'],semantic_score=derived))
    out=root/'report';out.mkdir(exist_ok=True)
    if rows:
        with (out/'evaluations.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(records=len(rows),scheduled=1440,raw_frozen_revision='b335f04f',derived_scorer_sha256=hashlib.sha256(Path('implementation/targeted_semantic_scoring.py').read_bytes()).hexdigest(),rubric_sha256=hashlib.sha256(Path('experiments/specs/targeted_semantic60/semantic_rubrics.json').read_bytes()).hexdigest(),scoring_scope='Conservative source/reference fact agreement; unscored requires review; not a complete semantic oracle',outcomes={k:dict(v) for k,v in counts.items()},semantic={k:dict(v) for k,v in semantic.items()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'semantic_scores.json').write_text(artifact_json(details)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
