"""Analyze synced cold/warm SchemaMason results; never accesses the GPU host."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('experiments/results/schemamason-rejected-warm-cold-20261209')
out=root/'analysis';out.mkdir(exist_ok=True)
rows=[]
for model in ['Qwen3-8B','Qwen3-4B']:
    directory=root/'raw'/model
    assert (directory/'complete.json').exists(), 'Incomplete model: '+model
    for p in sorted((directory/'evaluations').glob('*/*/result.json')):
        r=json.loads(p.read_text())
        rows.append(dict(model=model,task=r['id'],mode=r['measurement_mode'],status=r['status'],
            schema_valid=r.get('schema_valid'),semantic_valid=r.get('semantic_score',{}).get('passed'),
            seconds=r.get('timing',{}).get('measured_end_to_end_seconds'),
            preparation_seconds=r.get('timing',{}).get('schema_preparation_seconds'),
            generation_seconds=r.get('timing',{}).get('generation_seconds')))
assert len(rows)==208,len(rows)
with (out/'all-cells.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
summary={}
fig,axes=plt.subplots(2,1,figsize=(12,9),layout='constrained')
for ax,model in zip(axes,['Qwen3-8B','Qwen3-4B']):
    subset=[r for r in rows if r['model']==model]
    summary[model]={}
    for mode in ['cold','warm']:
        cells=[r for r in subset if r['mode']==mode]
        good=[r for r in cells if r['status']=='valid_completion']
        summary[model][mode]=dict(outcomes=dict(Counter(r['status'] for r in cells)),
            successful_documents=len(good),semantic_passes=sum(r['semantic_valid'] is True for r in good),
            mean_seconds=mean(r['seconds'] for r in good) if good else None,
            median_seconds=median(r['seconds'] for r in good) if good else None)
    tasks=sorted({r['task'] for r in subset if r['status']=='valid_completion'})
    for offset,mode,color in [(-.2,'cold','#3454D1'),(.2,'warm','#00A896')]:
        lookup={r['task']:r for r in subset if r['mode']==mode and r['status']=='valid_completion'}
        ax.bar([i+offset for i in range(len(tasks))],[lookup.get(t,{}).get('seconds',float('nan')) for t in tasks],
            width=.38,label='Cold: compilation + request' if mode=='cold' else 'Warm: precompiled request',color=color)
    ax.set_xticks(range(len(tasks)),tasks,rotation=20,ha='right');ax.set_ylabel('Seconds');ax.set_title(model+' — completed requests only');ax.legend()
fig.suptitle('SchemaMason: cold versus precompiled latency\nPreviously refused cohort · same A100 80GB · one attempt per condition')
fig.savefig(out/'cold-warm-per-task.png',dpi=180);fig.savefig(out/'cold-warm-per-task.pdf');plt.close(fig)
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
text=['# SchemaMason rejected-cohort GPU results','',
'52 previously refused schemas per model; cold and warm are separate fresh-KV requests. No baseline reruns.',
'Cold includes schema preparation plus validated request. Warm reuses the artifact. Model loading, semantic scoring, and result-file writes are excluded.',
'One attempt per mode: these means/medians are across tasks, not repeated-run stability estimates. Refusals are excluded from successful latency statistics and retained below.','',
'| Model | Mode | Schema-valid / 52 | Semantic passes | Mean seconds | Median seconds |',
'|---|---|---:|---:|---:|---:|']
for model, modes in summary.items():
    for mode,s in modes.items():
        text.append(f"| {model} | {mode} | {s['successful_documents']} | {s['semantic_passes']} | {s['mean_seconds']:.3f} | {s['median_seconds']:.3f} |")
text+=['','## All outcomes','']
for model,modes in summary.items():
    for mode,s in modes.items():text.append(f"- {model}, {mode}: {s['outcomes']}")
text+=['','![Cold and warm per-task latency](cold-warm-per-task.png)','',
'All raw records were synced to the Mac before analysis. See verification.json in the parent folder for hashes and the deployment receipt for exact code revisions.',
'This changed token-cap profile is a separate cohort from the original uniform-4096-token experiment. Do not overwrite or silently union its timings with the old configuration.']
(out/'RESULTS.md').write_text('\n'.join(text)+'\n')
print(json.dumps(summary,indent=2))
