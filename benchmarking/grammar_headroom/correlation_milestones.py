"""Export selected lexical and schema milestone traces from local measurements."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);args=ap.parse_args()
p=args.run_dir/'analysis';b=json.loads((p/'measured.json').read_text());a=json.loads((p/'lifetime_analysis.json').read_text())
fig,axs=plt.subplots(3,1,figsize=(15,12))
z=a[2];s=next(r for r in b['tasks'][2]['runs'] if r['mode']=='unconstrained')['steps'];c=z['containers'][1]
x=np.arange(140,192);axs[0].plot(x,[c['curve'][t-c['opening']] for t in x],label='First object opener (closed at step 32)',marker='.',lw=1)
for t in x:
 if s[t]['parser']['depth']==1:
  axs[0].axvspan(t-.4,t+.4,alpha=.15,color='orange')
for t in [154,155,156,157,183,184,185,186]:
 axs[0].annotate(f'{t}: {s[t]["token"]!r}',(t,c['curve'][t-c['opening']]),xytext=(0,28 if t%2 else 65),textcoords='offset points',rotation=55,fontsize=8)
axs[0].set(ylim=(0,.035),xlabel='Generation step',ylabel='Absolute attention weight',title='Completed does not mean inactive: an old opener pulses at later record boundaries (orange)');axs[0].legend()
x=np.arange(23,36);root=z['containers'][1];axs[1].plot(x,[root['curve'][t-root['opening']] for t in x],marker='o',label='Current object opener')
for t,label in [(29,'Last required NAME recognized'),(32,'Last value + object close'),(34,'Next object opens')]:axs[1].axvline(t,ls=':',c='gray');axs[1].text(t,.071,label,rotation=15,fontsize=8)
ax=axs[1].twinx();ax.step(x,[s[t]['schema_state'].get('required_remaining',np.nan) for t in x],where='post',c='orange',label='Required names remaining');ax.set(ylabel='Required names remaining',ylim=(-.2,5));axs[1].set(ylim=(0,.09),xlabel='Generation step',ylabel='Attention to opener',title='Schema name coverage, value completion and object completion are different events');axs[1].legend(loc='upper left');ax.legend(loc='lower right')
s=next(r for r in b['tasks'][4]['runs'] if r['mode']=='unconstrained')['steps'];x=np.arange(155,164)
axs[2].plot(x,[s[t]['probabilities']['entropy'] for t in x],marker='o',label='Raw next-token entropy')
ax=axs[2].twinx();ax.step(x,[s[t]['schema_state'].get('branch_candidates',np.nan) for t in x],where='post',c='orange',label='Schema candidate count');ax.set(ylabel='Conservative branch candidates',ylim=(0,7))
axs[2].set(yscale='log',xlabel='Generation step',ylabel='Next-token entropy (nats)',title='Radio air_rate: branch count falls only when the value is complete; uncertainty is already very low')
axs[2].set_xticks(x,[f'{t}\n{s[t]["token"]!r}' for t in x]);axs[2].legend(loc='upper left');ax.legend(loc='upper right')
fig.suptitle('Parser milestones have different timing and different attention consequences\nDescriptive traces; all layers and heads averaged. No causal attribution.');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(p/'figures'/f'parser_milestones.{ext}',dpi=220,bbox_inches='tight')
