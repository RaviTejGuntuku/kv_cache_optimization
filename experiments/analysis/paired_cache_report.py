"""Local-only report for raw synced paired-artifact-v2 evaluations."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
import statistics


def report(root):
    files=sorted(root.glob('*/evaluations/*.json'))
    rows=[];counts=defaultdict(Counter);pairs=defaultdict(dict)
    for path in files:
        r=json.loads(path.read_text());t=r.get('timing',{});system=r['system'];condition=r['condition']
        counts[(system,condition)][r['status']]+=1
        pairs[(r['id'],system)][condition]=r
        cpu=r.get('cpu_memory',{});gpu=r.get('gpu_memory',{})
        row=dict(task=r['id'],system=system,condition=condition,status=r['status'],
            preparation_seconds=t.get('schema_preparation_seconds'),
            initialization_seconds=t.get('initialization_seconds'),generation_seconds=t.get('generation_seconds'),
            validation_seconds=t.get('validation_seconds'),total_seconds=t.get('total_seconds'),
            generated_tokens=r.get('generated_tokens'),
            cpu_peak_rss_bytes=cpu.get('sampled_peak_summed_rss_bytes'),
            gpu_peak_allocated_bytes=gpu.get('peak_allocated_bytes'),
            source=str(path.relative_to(root)))
        metrics=r.get('mask_metrics',r.get('generation',{}).get('mask_metrics',{}))
        row['removed_mass_sum']=metrics.get('removed_mass_sum')
        rows.append(row)
    destination=root/'report';destination.mkdir(exist_ok=True)
    if rows:
        with (destination/'evaluations.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    paired=defaultdict(list)
    differences=[]
    for (task,system),p in pairs.items():
        if set(p)!={'cold','resident'}:continue
        c,w=p['cold'],p['resident']
        if c['status']=='valid_completion' and w['status']=='valid_completion':
            paired[system].append(dict(task=task,cold=c['timing']['total_seconds'],resident=w['timing']['total_seconds']))
        if c.get('output')!=w.get('output'):
            differences.append(dict(task=task,system=system,cold_status=c['status'],resident_status=w['status']))
    summary=dict(evaluations=len(rows),outcomes={s+' / '+c:dict(n) for (s,c),n in counts.items()},
        paired_valid={s:dict(n=len(v),median_cold_seconds=statistics.median(x['cold'] for x in v),
                            median_resident_seconds=statistics.median(x['resident'] for x in v)) for s,v in paired.items()},
        output_differences=differences)
    (destination/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
