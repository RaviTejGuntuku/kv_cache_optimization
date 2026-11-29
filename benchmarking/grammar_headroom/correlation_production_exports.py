"""Restore live/completed innermost-production attention comparisons."""
import argparse
import csv
import gzip
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def export(analysis, dest):
    tasks=json.loads((analysis/'measured.json').read_text())['tasks']
    gallery=json.loads((dest/'all_lifetimes.json').read_text())
    figures=analysis/'all_lifetime_figures'
    csv_rows=[]
    for task,item in zip(tasks,gallery):
        assert task['task_id']==item['task']
        run=next(r for r in task['runs'] if r['mode']=='unconstrained')
        sums=None;first=None;counts=None
        for layer in range(36):
            for head in range(32):
                rows=json.loads(gzip.decompress((analysis/'heads'/f'{run["run_id"]}-l{layer}-h{head}.json.gz').read_bytes()))
                values=np.array([[r['live_mass'],r['completed_mass']] for r in rows],dtype=float)
                cc=np.array([[r['live_count'],r['completed_count']] for r in rows])
                if sums is None:
                    sums=np.zeros_like(values);first=values.copy();counts=cc
                assert np.array_equal(counts,cc)
                sums+=values
        x=np.array([r['step'] for r in rows]);item['production']=[]
        for scope,mass in [('All 36 layers × 32 heads',sums/(36*32)),('Layer 0 · head 0',first)]:
            density=np.divide(mass,counts,out=np.full_like(mass,np.nan),where=counts>0)
            for i,step in enumerate(x):
                csv_rows.append([item['task'],scope,int(step),int(counts[i,0]),int(counts[i,1]),*mass[i],*[v if np.isfinite(v) else None for v in density[i]]])
            for metric,values,ylabel in [('per_token',density,'Mean attention per token (%)'),('total',mass,'Total attention to token group (%)')]:
                fig,ax=plt.subplots(figsize=(8,4.5))
                for group,color in [(0,'#0072b2'),(1,'#d55e00')]:
                    ax.scatter(x,values[:,group],s=10,alpha=.65,color=color,edgecolors='none')
                title=f'{item["task"]} · {scope}\nLive productions (blue) · completed productions (orange)'
                ax.set(xlabel='Generation step',ylabel=ylabel,ylim=(0,None))
                ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
                ax.spines[['top','right']].set_visible(False);fig.suptitle(title,fontsize=11);fig.tight_layout()
                stem=f'production_{item["task"]}_{"pooled" if scope.startswith("All") else "l0h0"}_{metric}'
                for ext in ['png','pdf']:
                    p=figures/f'{stem}.{ext}';fig.savefig(p,dpi=150,bbox_inches='tight');shutil.copy2(p,dest/p.name)
                plt.close(fig)
                item['production'].append({'file':stem,'title':title})
        print(item['task'],'production comparisons restored',flush=True)
    (dest/'all_lifetimes.json').write_text(json.dumps(gallery))
    with (dest/'production_attention.csv').open('w') as out:
        writer=csv.writer(out);writer.writerow(['task','scope','step','live_tokens','completed_tokens','live_total_attention','completed_total_attention','live_attention_per_token','completed_attention_per_token']);writer.writerows(csv_rows)
    page=(dest/'index.html').read_text()
    if "['production','Live vs completed productions']" not in page:
        page=page.replace("[['openers','Every opening token']", "[['production','Live vs completed productions'],['openers','Every opening token']")
    page=page.replace("previous||'openers'", "previous||'production'")
    page=page.replace('Mean attention across 36 layers × 32 heads','36 layers × 32 heads recorded')
    if 'href="production_attention.csv"' not in page:
        page=page.replace('<a href="opener_attention.csv">','<a href="production_attention.csv">Production CSV</a><a href="opener_attention.csv">')
    (dest/'index.html').write_text(page)
    methods=dest/'numerical_methods.txt'
    note='\nProduction comparison: at EACH step, generated tokens with exactly one identifiable innermost owner are classified by that owner\'s current completion status. Prompt, mixed-owner and unclassified tokens are excluded from both groups. Total mass is summed over group keys; per-token attention divides by the CURRENT group count. Empty groups have no per-token observation. Pooled and original layer-0/head-0 plots are separately labelled. No recency or lexical-role adjustment. CSV attention columns are fractions, not percentages.\n'
    if 'Production comparison:' not in methods.read_text():methods.write_text(methods.read_text()+note)
    with zipfile.ZipFile(dest/'all_lifetime_exports.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(figures.glob('*')):archive.write(path,path.name)
        for name in ['opener_attention.csv','field_attention.csv','lifetime_summary.csv','production_attention.csv','numerical_methods.txt']:archive.write(dest/name,name)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--site-dir',type=Path,required=True);args=ap.parse_args()
    export(args.run_dir/'analysis',args.site_dir/'exports')
