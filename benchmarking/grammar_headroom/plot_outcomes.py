"""Export scientific figures from the same matched-cohort aggregation as the UI."""
import argparse
import json
from pathlib import Path
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(analysis):
    root=Path(__file__).resolve().parents[2]
    script="""
const fs=require('fs');const {buildOutcomeCurves,outcomeLabels}=require('./tools/grammar_headroom_viewer/curves.js');
const b=JSON.parse(fs.readFileSync(process.argv[1]));const c=b.study.manifest.cohort;
const grid={context_limits:c.context_limits,preservation_fractions:c.preservation_fractions,policies:['full_kv','random','h2o'],decoding_modes:['unconstrained']};
console.log(JSON.stringify({...buildOutcomeCurves(b.tasks,grid),outcomeLabels}));
"""
    result=subprocess.run(['node','-e',script,str((analysis/'latest.json').resolve())],cwd=root,check=True,capture_output=True,text=True)
    data=json.loads(result.stdout);(analysis/'outcome-curves.json').write_text(json.dumps(data,indent=2)+'\n')
    n=len(data['matched_tasks']);markers={'circle':'o','square':'s','triangle':'^'}
    def draw(ax,key,title):
        for i,s in enumerate(data['series']):
            ax.plot([p['context'] for p in s['points']],[100*p['outcomes'][key]/p['n'] if p['n'] else float('nan') for p in s['points']],
                    color=s['color'],linestyle={'':'-','8 4':'--','2 4':':'}[s['dash']],marker=markers[s['marker']],
                    markerfacecolor='white',markersize=max(4,10-i),linewidth=max(1.2,4-i*.4),label=s['label'])
        ax.set(title=title,xlabel='MAX_CTX budget reference (tokens)',ylabel=f'Tasks (%) · matched N={n}',ylim=(-5,105),xticks=data['context_limits'],yticks=[0,25,50,75,100])
        ax.set_xticklabels([f'{x:,}' for x in data['context_limits']]);ax.grid(axis='y',alpha=.25);ax.spines[['top','right']].set_visible(False)
    plt.rcParams.update({'font.size':10,'axes.titlesize':12,'figure.dpi':150})
    fig,axes=plt.subplots(2,4,figsize=(20,8));flat=axes.ravel()
    for ax,(key,title) in zip(flat,data['outcomeLabels'].items()):
        draw(ax,key,title)
        single,one=plt.subplots(figsize=(7.8,5));draw(one,key,title);one.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1));single.tight_layout();single.savefig(analysis/f'outcome-{key}.png',bbox_inches='tight');plt.close(single)
    flat[-2].axis('off');flat[-1].axis('off');handles,labels=flat[0].get_legend_handles_labels();flat[-2].legend(handles,labels,loc='upper left',frameon=False,fontsize=10)
    flat[-1].text(0,1,'Grammar = JSON syntax + schema.\nSubtype panels break down the total.\n\nTarget eviction = 100 − preservation %.\nActual eviction varies by task.\nCoincident lines overlap; inspect the UI\nfor exact counts and line selection.\nFull KV is reused across context references.',transform=flat[-1].transAxes,fontsize=10,va='top',color='#5b6672')
    fig.suptitle('JSONSchemaBench · Qwen3-4B · KV eviction headroom pilot',fontsize=16)
    fig.text(.5,.015,f'{n} complete task matrices; {data["excluded_tasks"]} incomplete/unrun tasks excluded. Context references are memory budgets, not prompt truncation. Two measured x values only.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(analysis/'outcome-curves.png');fig.savefig(analysis/'outcome-curves.pdf');plt.close(fig)
    print(f'Exported six outcome figures plus PNG/PDF overview; matched N={n}.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--analysis',type=Path,required=True);a=ap.parse_args();plot(a.analysis)
