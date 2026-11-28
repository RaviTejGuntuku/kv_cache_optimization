"""Export every measured container/field lifetime without interpretive page prose."""
import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

ap = argparse.ArgumentParser()
ap.add_argument('--run-dir', type=Path, required=True)
ap.add_argument('--site-dir', type=Path, required=True)
args = ap.parse_args()
analysis = args.run_dir / 'analysis'
dest = args.site_dir / 'exports'
figures = analysis / 'all_lifetime_figures'
figures.mkdir(exist_ok=True)
tasks = json.loads((analysis / 'lifetime_analysis.json').read_text())
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 150})
manifest, opener_rows, field_rows, summary_rows = [], [], [], []

def figure():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.grid(alpha=.15)
    return fig, ax

def save(fig, name, title):
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        path = figures / f'{name}.{ext}'
        fig.savefig(path, bbox_inches='tight')
        shutil.copy2(path, dest / path.name)
    plt.close(fig)
    return {'file': name, 'title': title}

for task in tasks:
    name = task['task']
    item = {'task':name, 'openers':[], 'fields':[], 'scatter':[]}
    for i,c in enumerate(task['containers']):
        path = '/'+'/'.join(map(str,c['path']))
        title = f'{name} · {c["rule"]} {path}'
        fig,ax = figure()
        x = np.arange(c['opening']+1,c['opening']+len(c['curve']))
        y = np.array(c['curve'][1:])
        ax.plot(x,y,color='#155e9a',lw=1.4)
        ax.axvline(c['opening'],color='#287847',ls='--',lw=1)
        ax.axvline(c['close'],color='#bf4b19',ls='--',lw=1)
        ax.annotate(f"OPEN · step {c['opening']}", xy=(c['opening'],.96),
                    xycoords=('data','axes fraction'), xytext=(4,0), textcoords='offset points',
                    color='#287847',fontsize=10,ha='left',va='top',
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2})
        ax.annotate(f"CLOSE · step {c['close']}", xy=(c['close'],.83),
                    xycoords=('data','axes fraction'), xytext=(4 if c['close'] < (x[0]+x[-1])/2 else -4,0), textcoords='offset points',
                    color='#bf4b19',fontsize=10,ha='left' if c['close'] < (x[0]+x[-1])/2 else 'right',va='top',
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2})
        ax.set(xlabel='Generation step',ylabel='Attention to opening token (%)',ylim=(0,max(y)*1.1))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        item['openers'].append(save(fig,f'all_{name}_opener_{i:02d}',title))
        for j,v in enumerate(c['curve']):
            step=c['opening']+j
            opener_rows.append([name,path,c['id'],step,c['opening'],c['close'],step-c['close'],v,100*v])
        summary_rows.append([name,'opener',path,c['opening'],c['close'],c['active_mean'],c['at_close'],c['post_mean'],None])
    for i,f in enumerate(task['fields']):
        path = '/'+'/'.join(map(str,f['path']))
        title = f'{name} · {path} · value finishes at step {f["finish"]}'
        fig,ax = figure()
        x = np.arange(f['start'],f['start']+len(f['curve']))
        ax.plot(x,f['curve'],color='#155e9a',lw=1.4)
        ax.axvline(f['start'],color='#287847',ls='--',lw=1)
        ax.axvline(f['finish'],color='#bf4b19',ls='--',lw=1)
        ax.annotate(f"VALUE START · step {f['start']}", xy=(f['start'],.96),
                    xycoords=('data','axes fraction'), xytext=(4,0), textcoords='offset points',
                    color='#287847',fontsize=10,ha='left',va='top',
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2})
        ax.annotate(f"VALUE COMPLETE · step {f['finish']}", xy=(f['finish'],.83),
                    xycoords=('data','axes fraction'), xytext=(4 if f['finish'] < (x[0]+x[-1])/2 else -4,0), textcoords='offset points',
                    color='#bf4b19',fontsize=10,ha='left' if f['finish'] < (x[0]+x[-1])/2 else 'right',va='top',
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2})
        ax.set(xlabel='Generation step',ylabel='Attention per field-name token (%)',ylim=(0,max(f['curve'])*1.1))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        item['fields'].append(save(fig,f'all_{name}_field_{i:02d}',title))
        for j,v in enumerate(f['curve']):
            step=f['start']+j
            field_rows.append([name,path,step,f['start'],f['finish'],step-f['finish'],len(f['key_tokens']),v,100*v])
        summary_rows.append([name,'field',path,f['start'],f['finish'],f['value_mean'],None,None,f['post4_mean']])
    for kind in ['openers','fields']:
        if kind=='openers':
            pairs=[(c['active_mean'],c['at_close']) for c in task['containers'] if c['active_mean'] is not None]
            xlabel='Mean attention while object/array is open (%)'
            ylabel='Attention when object/array closes (%)'
            title=f'{name} · All opening tokens · n={len(pairs)}'
        else:
            pairs=[(f['value_mean'],f['post4_mean']) for f in task['fields'] if f['post4_mean'] is not None]
            xlabel='Mean attention while field value is written (%)'
            ylabel='Mean attention in next 4 steps (%)'
            title=f'{name} · All eligible field occurrences · n={len(pairs)}'
        fig,ax=figure();xx,yy=np.array(pairs).T
        ax.scatter(xx,yy,s=30,alpha=.65,color='#155e9a')
        hi=max(max(xx),max(yy))*1.1;ax.plot([0,hi],[0,hi],ls=':',c='#777',lw=1)
        ax.set(xlabel=xlabel,ylabel=ylabel,xlim=(0,hi),ylim=(0,hi))
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
        item['scatter'].append(save(fig,f'all_{name}_scatter_{kind}',title))
    manifest.append(item)
    print(name,len(item['openers']),len(item['fields']),flush=True)

for filename,header,rows in [
    ('opener_attention.csv',['task','path','production_id','step','opening_step','closing_step','relative_to_close','attention_weight','attention_percent'],opener_rows),
    ('field_attention.csv',['task','path','step','value_start_step','value_finish_step','relative_to_finish','name_token_count','attention_per_key','attention_percent_per_key'],field_rows),
    ('lifetime_summary.csv',['task','kind','path','start_step','finish_step','active_mean','at_close','all_later_mean','next_four_mean'],summary_rows)]:
    with (dest/filename).open('w') as out:
        writer=csv.writer(out);writer.writerow(header);writer.writerows(rows)
(dest/'all_lifetimes.json').write_text(json.dumps(manifest))
(dest/'numerical_methods.txt').write_text('Unconstrained runs; constrained attention arrays are identical. Equal mean across 36 layers and 32 heads; original attention normalization includes prompt keys.\nOpener plots exclude the opening query itself; CSV includes it. Dashed vertical line marks completion. Opener active mean excludes opening and closing queries. Later mean includes every remaining query.\nField plots follow tokens spelling the exact field name from the start of its value through EOS. Shared name/value shards are excluded. Field means are per name-token. Completion uses recorded incremental confirmation, including delimiters for numbers. Next-four means require all four subsequent queries.\nEach scatter point is one occurrence; dotted diagonal is equal attention. These are dependent observations from five outputs, not independent samples. Blank CSV cells denote unavailable windows, not zero. No causal or eviction-safety claims.\n')
with zipfile.ZipFile(dest/'all_lifetime_exports.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(figures.glob('*')):archive.write(path,path.name)
    for name in ['opener_attention.csv','field_attention.csv','lifetime_summary.csv','numerical_methods.txt']:archive.write(dest/name,name)
page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>JSON attention measurements</title><style>
*{box-sizing:border-box}body{margin:0;background:#f7f8fa;color:#192a39;font:16px system-ui}main{max-width:1500px;margin:auto;padding:24px}h1{font-size:25px}nav{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}a{color:#155e9a}select{font:inherit;padding:9px;margin:6px 12px 12px 0}#charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}figure{background:white;border:1px solid #dbe1e7;margin:0;padding:12px}img{display:block;width:100%;height:auto}.downloads{font-size:13px;text-align:right;padding:4px}@media(max-width:850px){#charts{grid-template-columns:1fr}main{padding:12px}}</style></head><body><main>
<h1>5 tasks · 48 object/array openers · 125 field occurrences<br>Mean attention across 36 layers × 32 heads</h1>
<nav><a href="../">Layer / head viewer</a><a href="opener_attention.csv">Opener CSV</a><a href="field_attention.csv">Field CSV</a><a href="lifetime_summary.csv">Summary CSV</a><a href="all_lifetime_exports.zip">All PNGs + PDFs + CSVs</a></nav>
<select id="task" aria-label="JSON task"></select><select id="kind" aria-label="Measurements"></select><div id="charts"></div>
<script>
fetch('all_lifetimes.json').then(r=>r.json()).then(data=>{
 const task=document.getElementById('task'),kind=document.getElementById('kind'),charts=document.getElementById('charts');
 for(const t of data){const o=new Option(t.task,t.task);o.selected=t.task==='connections-long';task.add(o)}
 function render(){const t=data.find(t=>t.task===task.value);charts.replaceChildren();for(const c of t[kind.value]){const fig=document.createElement('figure'),img=document.createElement('img'),links=document.createElement('div');img.src=c.file+'.png?v=boundaries';img.alt=c.title;img.loading='lazy';links.className='downloads';for(const ext of ['png','pdf']){const a=document.createElement('a');a.href=c.file+'.'+ext;a.textContent=ext.toUpperCase();links.append(a,document.createTextNode(' '))}fig.append(img,links);charts.append(fig)}}
 function selectTask(){const previous=kind.value;kind.replaceChildren();const t=data.find(t=>t.task===task.value);for(const [key,title] of [['openers','Every opening token'],['fields','Every field occurrence'],['scatter','Completion scatterplots']]){kind.add(new Option(title+' ('+t[key].length+')',key))}kind.value=previous||'openers';render()}
 task.addEventListener('change',selectTask);kind.addEventListener('change',render);selectTask();
});
</script></main></body></html>'''
(dest/'index.html').write_text(page)
print('Exported',len(opener_rows),'opener rows;',len(field_rows),'field rows;',len(list(figures.glob('*.png'))),'charts',flush=True)
from benchmarking.grammar_headroom.correlation_production_exports import export
export(analysis, dest)
