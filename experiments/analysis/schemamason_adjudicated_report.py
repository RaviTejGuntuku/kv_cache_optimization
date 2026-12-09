"""Apply explicit review decisions to derived reports, preserving raw measurements."""
import csv
import itertools
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'results/schemamason-20261208/analysis'
SYSTEMS = ['ours','xgrammar_any_order','llguidance','unconstrained']
NAMES = ['SchemaMason','XGrammar','llguidance','Unconstrained']
MODELS = ['qwen8b','qwen14b','mistral7b','mistralnemo']


def main():
    archive = ROOT/'original-automatic'; archive.mkdir(exist_ok=True)
    for name in ('summary.json','scheduled-cells.csv','results.md','four-model-headlines.png'):
        if not (archive/name).exists(): shutil.copy2(ROOT/name, archive/name)
    review = json.loads((ROOT/'semantic-review.json').read_text())
    decisions = {r['detail']:r for r in review['reviewed']}
    assert len(decisions)==55
    assert sum(r['decision_basis']=='user_rubric_override' for r in decisions.values())==9
    summary = json.loads((archive/'summary.json').read_text())
    with (archive/'scheduled-cells.csv').open() as f: cells = list(csv.DictReader(f))
    details = {str(p.relative_to(ROOT)):json.loads(p.read_text()) for p in (ROOT/'details').glob('*/*.json')}
    keyed = {(d['model'],d['task'],d['system']):(path,d) for path,d in details.items()}
    for c in cells:
        path,d = keyed[c['model'],c['task'],c['system']]
        for k in ('record_present','schema_valid','schema_verdict_agrees','semantic_pass','joint_pass'):
            c[k] = c[k]=='True'
        for k in ('warm_seconds','cold_seconds'):
            c[k] = float(c[k]) if c[k] else None
        c['slug'] = d['slug']
        c['original_semantic_pass'] = c['semantic_pass']
        c['original_semantic_status'] = c['semantic_status']
        c['adjudication_basis'] = 'original_automatic'
        if path in decisions:
            r = decisions[path]
            assert c['semantic_status']=='unscored'
            c['semantic_pass'] = r['verdict']=='pass'
            c['semantic_status'] = 'semantic_pass' if c['semantic_pass'] else 'semantic_fail'
            c['adjudication_basis'] = r['decision_basis']
            d['semantic_adjudication'] = dict(passed=c['semantic_pass'],status=c['semantic_status'],
                basis=r['decision_basis'],reason=r['reason'],review_version=review['version'])
            (ROOT/path).write_text(json.dumps(d,ensure_ascii=False))
        c['joint_pass'] = c['schema_valid'] and c['semantic_pass']
    assert len(cells)==960
    for g in summary['cohorts']:
        cohort = [c for c in cells if c['model']==g['model'] and c['system']==g['system']]
        assert len(cohort)==60
        g['original_automatic'] = {k:g[k] for k in ('semantic_pass','joint_pass','needs_review','semantic_statuses')}
        g['slug'] = cohort[0]['slug']
        g['semantic_pass'] = sum(c['semantic_pass'] for c in cohort)
        g['joint_pass'] = sum(c['joint_pass'] for c in cohort)
        assert g['schema_valid']==sum(c['schema_valid'] for c in cohort)
        g['semantic_statuses'] = dict(Counter(c['semantic_status'] for c in cohort))
        g['needs_review'] = 0
        g['adjudicated_cells'] = sum(c['adjudication_basis']!='original_automatic' for c in cohort)
        g['user_approved_passes'] = sum(c['adjudication_basis']=='user_rubric_override' for c in cohort)
        for k in ('semantic_pass','joint_pass','schema_valid'):g[k+'_rate'] = g[k]/60
    paired=[]
    for slug in MODELS:
        cohort={(c['task'],c['system']):c for c in cells if c['slug']==slug}; tasks=sorted({t for t,s in cohort})
        for left,right in itertools.combinations(SYSTEMS,2):
            pairs=[(cohort[t,left],cohort[t,right]) for t in tasks]
            ratios=[b['warm_seconds']/a['warm_seconds'] for a,b in pairs if a['joint_pass'] and b['joint_pass'] and a['warm_seconds'] and b['warm_seconds']]
            paired.append(dict(model=pairs[0][0]['model'],left=left,right=right,paired_denominator=60,
                jointly_successful_warm_timing=dict(n=len(ratios),median_right_over_left=float(np.median(ratios)) if ratios else None),
                joint_pass_difference=sum(int(a['joint_pass'])-int(b['joint_pass']) for a,b in pairs)/60))
    summary['paired']=paired
    summary['semantic']='Adjudicated: 55 review-only outputs resolved (34 pass, 21 fail), including nine explicit user-approved M-eval-462 passes. Original automated scores archived; no model reruns.'
    summary['review_version']=review['version']
    summary['original_automatic_report']='original-automatic/summary.json'
    summary['totals_by_method']=[]
    for system in SYSTEMS:
        cohort=[c for c in cells if c['system']==system]
        summary['totals_by_method'].append(dict(system=system,scheduled=240,
            **{k:sum(c[k] for c in cohort) for k in ('schema_valid','semantic_pass','joint_pass')},
            original_semantic_pass=sum(c['original_semantic_pass'] for c in cohort)))
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (ROOT/'scheduled-cells.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(cells[0]));writer.writeheader();writer.writerows(cells)
    fig,axes=plt.subplots(2,2,figsize=(15,10),sharey=True)
    for ax,slug in zip(axes.flat,MODELS):
        gs=[next(g for g in summary['cohorts'] if g['slug']==slug and g['system']==system) for system in SYSTEMS]
        for offset,metric,color,label in [(-.25,'schema_valid','#4c78a8','Schema valid'),(0,'semantic_pass','#e18a2a','Semantic pass'),(.25,'joint_pass','#269468','Joint pass')]:
            bars=ax.bar(np.arange(4)+offset,[g[metric]/60 for g in gs],width=.24,color=color,label=label)
            ax.bar_label(bars,labels=[str(g[metric]) for g in gs],fontsize=8,padding=2)
        ax.set_title(gs[0]['model'],fontsize=11);ax.set_xticks(range(4),NAMES,rotation=12);ax.set_ylim(0,1.08)
        ax.set_ylabel('Fraction of 60 scheduled tasks');ax.grid(axis='y',alpha=.15);ax.legend(fontsize=8)
    fig.suptitle('SchemaMason · Adjudicated schema, semantic and joint validity\nIncludes nine user-approved M-eval-462 passes · labels are counts / 60 · no exclusions',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.94))
    for ext in ('png','svg'):fig.savefig(ROOT/f'four-model-headlines.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)
    lines=['# SchemaMason adjudicated results','',summary['semantic'],'',
        'All 60 scheduled tasks remain in each model/method denominator. Joint = schema-valid document AND semantic pass. Noncompletion and rejection remain failures to produce a joint-valid result.','',
        '| Model | Method | Schema valid | Semantic pass | Joint pass | Original semantic pass |',
        '|---|---|---:|---:|---:|---:|']
    for slug in MODELS:
        for system,name in zip(SYSTEMS,NAMES):
            g=next(g for g in summary['cohorts'] if g['slug']==slug and g['system']==system)
            lines.append(f"| {slug} | {name} | {g['schema_valid']}/60 | {g['semantic_pass']}/60 | {g['joint_pass']}/60 | {g['original_automatic']['semantic_pass']}/60 |")
    lines += ['','## Totals across four models','','| Method | Schema valid | Semantic pass | Joint pass |','|---|---:|---:|---:|']
    for g in summary['totals_by_method']:
        lines.append(f"| {NAMES[SYSTEMS.index(g['system'])]} | {g['schema_valid']}/240 | {g['semantic_pass']}/240 | {g['joint_pass']}/240 |")
    lines += ['','## Interpretation','','No schema result, latency measurement, prompt or raw score changed. 75 already-failing outputs with additional review flags retain their existing failure verdicts. Unscored noncompleted requests are not unresolved semantic reviews. Updated paired joint-success timings are in summary.json; membership changes reflect adjudication, not faster execution.','',
        'The original automatic report is retained in [original-automatic/results.md](original-automatic/results.md). All individual judgments and user-override provenance are in [semantic-review.json](semantic-review.json).','']
    (ROOT/'results.md').write_text('\n'.join(lines))
    print(json.dumps(summary['totals_by_method'],indent=2))
    print('Verified 960 rows; 55 adjudications; nine user overrides; schema counts unchanged.')


if __name__=='__main__':main()
