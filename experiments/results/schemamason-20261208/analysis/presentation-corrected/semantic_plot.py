import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
root=Path('experiments/results/schemamason-20261208/analysis');out=root/'presentation-corrected'
rows=list(csv.DictReader((root/'scheduled-cells.csv').open()))
systems=['ours','xgrammar_any_order','llguidance','unconstrained'];names=['SchemaMason','XGrammar','llguidance','Unconstrained']
models=['qwen8b','qwen14b','mistral7b','mistralnemo'];titles=['Qwen3-8B','Qwen3-14B','Mistral-7B-Instruct-v0.3','Mistral-Nemo-Instruct-2407']
for r in rows:
 r['outcome']='pass' if r['semantic_pass']=='True' else ('unscored' if r['semantic_status']=='unscored' else 'fail')
fig,axes=plt.subplots(2,2,figsize=(15,8))
colors=['#269468','#f07836','#87919e'];labels=['Semantic pass','Semantic fail','Not scored / no completion']
for ax,model,title in zip(axes.flat,models,titles):
 left=[0]*4
 for st,color in zip(['pass','fail','unscored'],colors):
  vals=[sum(r['slug']==model and r['system']==s and r['outcome']==st for r in rows) for s in systems]
  ax.barh(names,vals,left=left,color=color)
  for i,v in enumerate(vals):
   if v:ax.text(left[i]+v/2,i,str(v),ha='center',va='center',color='white' if st=='pass' else 'black')
  left=[a+b for a,b in zip(left,vals)]
 assert left==[60]*4
 context=json.loads((Path('experiments/results/schemamason-final-token-20261209')/f'preflight-{model}'/'manifest.json').read_text())['context_limit']
 ax.invert_yaxis();ax.set_xlim(0,60);ax.set_title(f'{title}\nContext window: {context:,} tokens',fontsize=13);ax.set_xlabel('Scheduled tasks (60 per method)')
fig.suptitle('Semantic accuracy · adjudicated outcomes',fontsize=20)
fig.legend([Patch(color=c) for c in colors],labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,.045))
fig.tight_layout(rect=(0,.15,1,.94))
fig.savefig(out/'semantic-outcomes.png',dpi=160);fig.savefig(out/'semantic-outcomes.svg')
