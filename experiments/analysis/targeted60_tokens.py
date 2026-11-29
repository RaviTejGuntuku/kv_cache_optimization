"""Matched-task generated-token comparison; includes every hole answer token."""
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('experiments/results/20261129_targeted60_l40s/report')
SYSTEMS=['ours','xgrammar_ordered','llguidance','unconstrained']
LABELS=['Ours','XGrammar','llguidance','Unconstrained']
COLORS=['#17856c','#4f77b4','#e39639','#a44e71']

def main():
    overview=json.loads((ROOT/'website.json').read_text())
    tasks=[]
    for task in overview['tasks']:
        raw=json.loads((ROOT/'tasks'/f'{task["id"]}.json').read_text())
        counts={}
        for system in SYSTEMS:
            records=[r for r in raw['records'] if r['system']==system and r['condition']=='resident' and r['status']=='valid_completion' and not r['timing_excluded'] and isinstance(r.get('generated_tokens'),int)]
            if records: counts[system]=statistics.median(r['generated_tokens'] for r in records)
        if all(s in counts and task['systems'][s]['status']=='valid_completion' for s in SYSTEMS):
            tasks.append(dict(id=task['id'],tokens=counts,semantic_pass_all=all(task['systems'][s]['semantic']=='semantic_pass' for s in SYSTEMS)))
    cohorts=[tasks,[t for t in tasks if t['semantic_pass_all']]]
    fig,axes=plt.subplots(1,2,figsize=(12,5.4),layout='constrained',sharey=True)
    report=[]
    for ax,cohort,title in zip(axes,cohorts,['Schema-valid in all four systems','Schema-valid + semantic pass in all four']):
        values=[statistics.mean(t['tokens'][s] for t in cohort) for s in SYSTEMS]
        saving=100*(1-values[0]/values[1])
        ax.bar(LABELS,values,color=COLORS,width=.62)
        for i,value in enumerate(values): ax.text(i,value+3,f'{value:.1f}',ha='center',fontsize=11,fontweight='bold')
        ax.set_title(f'{title}\nSame {len(cohort)} tasks per system',fontsize=12)
        ax.tick_params(axis='x',rotation=15)
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
        ax.text(.5,.95,f'Ours: {saving:.1f}% fewer tokens than XGrammar' if saving>=0 else f'Ours: {-saving:.1f}% more tokens than XGrammar',transform=ax.transAxes,ha='center',va='top',fontsize=10)
        report.append(dict(cohort=title,n=len(cohort),task_ids=[t['id'] for t in cohort],mean_generated_tokens=dict(zip(SYSTEMS,values)),ours_savings_vs_xgrammar_percent=saving))
    axes[0].set_ylabel('Mean model-generated tokens per document')
    top=max(ax.get_ylim()[1] for ax in axes);axes[0].set_ylim(0,top*1.22)
    fig.suptitle('Generated-token savings · Qwen3-8B · reasoning off',fontsize=16)
    fig.supxlabel('Resident artifacts; median clean repetitions per task. All hole answers included.\nExcludes prompt/prefill tokens and deterministic JSON text. Semantic scores include source review.',fontsize=9)
    fig.savefig(ROOT/'token_savings.png',dpi=190)
    fig.savefig(ROOT/'token_savings.svg')
    (ROOT/'token_savings.json').write_text(json.dumps(dict(cohorts=report,tasks=tasks),indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
