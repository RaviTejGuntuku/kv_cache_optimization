import csv,json
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
root=Path('experiments/results/schemamason-20261208/analysis');out=root/'presentation-corrected'
rows=list(csv.DictReader((root/'scheduled-cells.csv').open()))
systems=['ours','xgrammar_any_order','llguidance','unconstrained'];names=['SchemaMason','XGrammar','llguidance','Unconstrained']
models=['qwen8b','qwen14b','mistral7b','mistralnemo'];titles=['Qwen3-8B','Qwen3-14B','Mistral-7B-Instruct-v0.3','Mistral-Nemo-Instruct-2407']
overlays=[]
for r in rows:
 if r['system']=='ours' and r['status']=='context_exhaustion':
  matches=[p for p in Path('experiments/results/schemamason-final-token-20261209/preflight-mistral7b').glob('[0-9]*.json') if json.loads(p.read_text())['task']==r['task']]
  assert len(matches)==1
  cert=json.loads(matches[0].read_text());assert cert['status']=='context_rejection'
  overlays.append(dict(task=r['task'],original_status=r['status'],display_status='corrected_aot',evidence=str(matches[0])))
  r['status']='compiler_rejection'
assert len(overlays)==8
(out/'overlay.json').write_text(json.dumps(overlays,indent=2))
statuses=['valid_completion','compiler_rejection','invalid_json','schema_invalid','generation_deadline','runtime_failure']
labels=['Conformant JSON','AOT rejection','Malformed JSON','Schema violation','Historical timeout','GPU out of memory']
colors=['#269468','#87919e','#d32f2f','#f07836','#d3aa13','#422756']
fig,axes=plt.subplots(2,2,figsize=(15,8))
for ax,model,title in zip(axes.flat,models,titles):
 left=[0]*4
 for st,label,color in zip(statuses,labels,colors):
  vals=[sum(r['slug']==model and r['system']==s and r['status']==st for r in rows) for s in systems]
  ax.barh(names,vals,left=left,color=color,hatch='///' if st=='corrected_aot' else None)
  for i,v in enumerate(vals):
   if v: ax.text(left[i]+v/2,i,str(v),ha='center',va='center',color='white' if st in ['valid_completion','runtime_failure','invalid_json'] else 'black')
  left=[a+b for a,b in zip(left,vals)]
 assert left==[60]*4
 ax.invert_yaxis();ax.set_xlim(0,60);context=json.loads((Path('experiments/results/schemamason-final-token-20261209')/f'preflight-{model}'/'manifest.json').read_text())['context_limit'];ax.set_title(f'{title}\nContext window: {context:,} tokens',fontsize=13);ax.set_xlabel('Scheduled tasks (60 per method)')
fig.suptitle('Schema outcomes · successes and failures',fontsize=20)
fig.legend([Patch(facecolor=c,hatch='///' if s=='corrected_aot' else None) for c,s in zip(colors,statuses)],labels,loc='lower center',ncol=4,bbox_to_anchor=(.5,.045))

fig.tight_layout(rect=(0,.15,1,.94))
fig.savefig(out/'schema-outcomes-corrected.png',dpi=160);fig.savefig(out/'schema-outcomes-corrected.svg');plt.close(fig)
