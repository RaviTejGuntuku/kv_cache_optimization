"""Annotated completion example and an export bundle, using local event results."""
import json
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]/'experiments/results/20261020T123200Z__cfg_attention_study/analysis'
data=json.loads((root/'completion_events.json').read_text());bundle=json.loads((root/'measured.json').read_text());out=root/'figures'
ev=min((e for e in data['events'] if e['task']=='connections-long'),key=lambda e:e['completion_step'])
run=next(r for t in bundle['tasks'] if t['task_id']==ev['task'] for r in t['runs'] if r['mode']=='unconstrained');t=ev['completion_step'];x=np.arange(-4,9)
fig,axs=plt.subplots(3,1,figsize=(13,9),gridspec_kw={'height_ratios':[2,1,1]})
for field,label in [('attention','Matching opening-token key'),('interior_attention','Old interior keys (mean per key)'),('older_control_attention','Up to four keys immediately before opener')]:
 vals=np.array(ev[field][4:],dtype=float);base=np.mean(vals[:4]);axs[0].plot(x,vals/base,marker='o',ms=4,label=label)
axs[0].axhline(1,c='gray',ls=':');axs[0].set(ylabel='Attention / own pre-event mean',title='Boundary attention persists briefly while interior attention declines');axs[0].legend(fontsize=9)
axs[1].step(x,[run['steps'][t+int(dt)]['parser']['depth'] for dt in x],where='mid');axs[1].set(ylabel='Container depth',yticks=[1,2],xlabel='Steps relative to closing token')
for ax in axs[:2]:ax.axvline(0,c='black',ls='--');ax.grid(alpha=.2);ax.set_xticks(x)
axs[2].axis('off');labels=[f'{dt:+d}  {run["steps"][t+dt]["token"]!r}' for dt in range(-2,5)];axs[2].text(0,.95,'Consumed LLM token shards:\n'+'\n'.join(labels),family='monospace',va='top',fontsize=10);axs[2].text(.55,.95,'t = 0: completion of the first connection object\nt = +2: next object opens\nt = +3: its "ip" key begins\n\nAll layers/heads pooled. One illustrative event,\nselected as the first eligible event in this task.',va='top',fontsize=10)
fig.suptitle(f'Annotated example: connections-long, completion at generation step {t}',fontsize=14);fig.tight_layout(rect=(0,0,1,.95))
for ext in ['png','pdf']:fig.savefig(out/f'event_example_connections_long.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
lines=['# Production completion: event-aligned attention','','Event zero consumes the LLM token containing the closing delimiter. Event -1 predicts that token. Baseline is the mean of the four preceding queries (-4 through -1). Post-event is +1 through +4. Results use unconstrained runs and all-layer/head pooled attention unless labeled.','','| Task | Eligible events | Opener at close / pre | Opener post / pre | Old interior post / pre |','|---|---:|---:|---:|---:|']
for s in data['tasks']:
 a=s['all'];lines.append(f"| {s['task']} | {s['events']} | {a['median_close_fold']:.2f} | {a['median_post_fold']:.2f} | {a['interior_attention_post_fold']:.2f} |")
lines+=['','There are 37 eligible internal container-completion events. Full +/-8-step windows and an opener present throughout are required. Eleven events are excluded for insufficient window/opener age. Task-ending events lack post-event generation and are not in these paired comparisons. All retained events have one container closer in their LLM token, but tokens can also contain quotes, commas or whitespace. Nested closures often occur on adjacent steps, so event windows overlap. Events are not independent replicates.','','The opener and interior behave differently. In connections-long, the median opener ratio is 1.54 at completion, 2.15 two steps later, 0.41 three steps later, and 0.11 eight steps later. The post-window average alone hides this short-lived peak. In the first such event, the next object opens at +2 and its ip key starts at +3. This is a temporal association, not proof that the model executes a grammar-matching algorithm.','','Old interior keys are fixed before the pre-window begins and exclude the opening-token key; they can belong to descendant productions. Their post/pre ratio is 0.20–0.53 across tasks. A nearby older-key comparison also declines in the connection tasks and locks, so the decline is not uniquely attributable to completion. In nested-person and radio-config, nearby older keys instead rise while the old interior declines. These controls are not exact age/role matches.','','Figures:','- events_matching_opener: event curves, median and event interquartile range (not confidence intervals).','- events_scatterplots: paired before/closing/after and opener age.','- events_layer_heatmaps: all 36 layers across event time.','- events_head_heatmaps: all 36 x 32 heads at completion. Color scales are clipped at +/-2 log2 units.','- events_entropy_and_interior: output uncertainty and old interior attention.','- event_example_connections_long: annotated first eligible event.','- viewer_*: all eight viewer panels for each task/mode, at layer 0/head 0 except the explicitly pooled opener panel. These are examples of the viewer, not exhaustive head exports.','','All figures have PNG (220 dpi) and vector PDF versions. No statistical significance or causal interpretation is asserted.']
(out/'README.md').write_text('\n'.join(lines)+'\n')
with zipfile.ZipFile(root/'matplotlib_figures.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for f in sorted(out.iterdir()):
  if f.suffix in ('.png','.pdf','.md'):z.write(f,arcname=f.name)
print('Exported',len(list(out.glob('*.png'))),'PNGs plus PDFs;',root/'matplotlib_figures.zip')
