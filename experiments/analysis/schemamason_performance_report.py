"""Analyze locally synced paired GPU measurements, retaining every repetition."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


def trajectory(row):
    return [(c.get('input_ids'),c.get('output_ids')) for c in row['calls']]


def summarize(root, output):
    rows=[]
    for p in sorted(root.glob('rep-*/*/evaluations/*.json')):
        r=json.loads(p.read_text());r['local_raw_path']=str(p.resolve());rows.append(r)
    if not rows:raise ValueError('No synced measured rows')
    groups={};pairs={}
    for r in rows:
        key=(r['task'],r['regime'],r['arm']);groups.setdefault(key,[]).append(r)
        pairs.setdefault((r['task'],r['regime'],r['repetition']),{})[r['arm']]=r
    mismatches=[]
    for key,pair in pairs.items():
        if set(pair)=={'control','optimized'}:
            a,b=pair['control'],pair['optimized']
            if trajectory(a)!=trajectory(b) or a['output']!=b['output']:mismatches.append(key)
    stats=[];extend=set();unstable=set()
    for (task,regime,arm),rs in sorted(groups.items()):
        values=[r['end_to_end_seconds'] for r in rs]
        mean=statistics.mean(values);sd=statistics.stdev(values) if len(values)>1 else 0
        cv=sd/mean
        if len(values)>=5 and len(values)<10 and cv>.10:extend.add(task)
        if len(values)>=10 and cv>.10:unstable.add(task)
        stats.append(dict(task=task,regime=regime,arm=arm,n=len(values),mean=mean,
                          median=statistics.median(values),stddev=sd,cv=cv,observations=values))
    all_valid=all(r['status']=='valid_completion' and r.get('schema_valid') is True for r in rows)
    expected=set(json.loads(Path('experiments/specs/schemamason_performance_pilot/selection.json').read_text())['selected'])
    complete=(set(r['task'] for r in rows)==expected and len(groups)==len(expected)*4 and
              all(set(v)=={'control','optimized'} for v in pairs.values()) and all(s['n']>=5 for s in stats))
    fingerprints={}
    for r in rows:
        digest=hashlib.sha256(json.dumps([trajectory(r),r['output']]).encode()).hexdigest()
        fingerprints.setdefault(r['task'],set()).add(digest)
    varying=[task for task,values in fingerprints.items() if len(values)>1]
    ratios=[]
    for task in sorted({r['task'] for r in rows}):
        g={s['arm']:s for s in stats if s['task']==task and s['regime']=='precompiled'}
        if set(g)=={'control','optimized'}:ratios.append(g['control']['median']/g['optimized']['median'])
    interval=None
    if ratios:
        import numpy as np
        rng=np.random.default_rng(0)
        boot=np.median(rng.choice(ratios,size=(10000,len(ratios)),replace=True),axis=1)
        interval=[float(v) for v in np.quantile(boot,[.025,.975])]
    speedup=statistics.median(ratios) if ratios else None
    gate=bool(complete and all_valid and not mismatches and not varying and not extend and not unstable and speedup>=1.05 and interval[0]>1)
    report=dict(records=len(rows),all_valid=all_valid,complete_paired_five_repetitions=complete,
        trajectory_mismatches=mismatches,trajectory_variation_across_repetitions_or_regimes=varying,unstable_after_ten=sorted(unstable),extend_tasks_to_ten=sorted(extend),statistics=stats,
        median_per_task_precompiled_speedup=speedup,paired_task_bootstrap_95_interval=interval,
        full_run_performance_gate=gate,scope='Six admission-eligible tasks; not the full-suite performance or accuracy result')
    output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'observations.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['task','regime','arm','repetition','status','end_to_end_seconds','local_raw_path']);writer.writeheader()
        for r in rows:writer.writerow({k:r[k] for k in writer.fieldnames})
    lines=['# Matched GPU performance pilot','',f'{len(rows)} measured requests; all valid: {all_valid}; trajectory mismatches: {len(mismatches)}.','',
        '| Task | Regime | Version | n | Mean (s) | Median (s) | Std dev (s) | CV |','|---|---|---|---:|---:|---:|---:|---:|']
    for s in stats:lines.append(f"| {s['task']} | {s['regime']} | {s['arm']} | {s['n']} | {s['mean']:.4f} | {s['median']:.4f} | {s['stddev']:.4f} | {s['cv']:.1%} |")
    lines+=['',f'Median task-level precompiled speedup: {speedup:.4f}×; paired task bootstrap 95% interval: {interval}.',
        f'Performance gate for full rerun: {gate}. Tasks requiring ten observations: {sorted(extend)}.',
        '', 'Both endpoints include final validation. Compile-included requests disable the compiler cache. Precompiled requests begin with a prepared schema and fresh document KV. Model load, unscored warm-ups, reference scoring and measurement-record serialization are outside the timer.',
        '', 'All observations are retained. Timing repetitions are not independent semantic trials. The subset was selected by admission and task-ID order, not observed speedup. Original 960-cell results are unchanged.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='statistics'},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summarize(a.raw,a.output)
