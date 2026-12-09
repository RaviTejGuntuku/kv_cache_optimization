"""Analyze verified per-hole rerun without replacing the prior cohort."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/results/schemamason-per-hole-20261209'
OLD=ROOT/'experiments/results/schemamason-preparation-fix-20261209'
OUT=RUN/'analysis';OUT.mkdir(exist_ok=True)
rows=[]
def status(d):
    if d['status']=='preparation_failure' and d.get('error_type')=='CompletionUncertified' and d.get('error')=='TOKEN_FIELDWISE_COMPLETION_UNCERTIFIED':return 'compiler_rejection'
    return d['status']
for model in ['qwen8b','qwen4b']:
    base=RUN/'raw'/model
    for name,sha in json.loads((base/'SHA256.json').read_text()).items():
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sha,name
    files=list((base/'pilot/evaluations').glob('*/result.json'))+list((base/'full/evaluations').glob('*/result.json'))
    assert len(files)==60 and len({json.loads(p.read_text())['id'] for p in files})==60
    for p in files:
        d=json.loads(p.read_text());old=json.loads((OLD/'raw'/model/'full/evaluations'/(d['id']+'__ours')/'result.json').read_text())
        t=d.get('timing',{});ot=old.get('timing',{});warm=t.get('validated_request_seconds');prep=t.get('schema_preparation_seconds',d.get('preparation_seconds'))
        rows.append(dict(model=model,id=d['id'],old_status=status(old),new_status=status(d),
            old_joint=old.get('joint_valid') is True,new_joint=d.get('joint_valid') is True,
            semantic_status=d.get('semantic_score',{}).get('status'),warm=warm,prep=prep,cold=warm+prep if warm is not None and prep is not None else None,
            old_warm=ot.get('validated_request_seconds'),old_cold=(ot.get('validated_request_seconds',0)+ot.get('schema_preparation_seconds',0)),
            same_output=d.get('output')==old.get('output'),
            same_token_sequence=[(c['input_ids'],c['output_ids']) for c in d.get('calls',[])]==[(c['input_ids'],c['output_ids']) for c in old.get('calls',[])],
            reason=d.get('error',str(d.get('detail',''))),source=str(p.relative_to(RUN))))
with (OUT/'cells.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary={};lines=['# Per-hole token repair: measured results','',
'Both frozen Qwen revisions; BF16, strict determinism, greedy seed 0, reasoning off. One attempt per task in this new configuration; first three pilot tasks plus 57 remaining tasks per model. Raw files synced and SHA256-verified locally. Baselines were not rerun.','',
'The generation policy changed from 4096 tokens per hole to a 512-token default with explicit scalar/numeric JSON Pointer caps (128/32, EOS included). Prompt text and schema constraints are unchanged. This is a new configuration, not a silent replacement of old measurements.','']
for m in ['qwen8b','qwen4b']:
    rr=[r for r in rows if r['model']==m];valid=[r for r in rr if r['new_status']=='valid_completion'];paired=[r for r in valid if r['old_status']=='valid_completion']
    summary[m]=dict(old=dict(Counter(r['old_status'] for r in rr)),new=dict(Counter(r['new_status'] for r in rr)),
        recovered=[r['id'] for r in valid if r['old_status']!='valid_completion'],joint=sum(r['new_joint'] for r in rr),
        semantic_unresolved=sum(r['semantic_status']=='unscored' for r in valid),
        original_admission_regressions=[r['id'] for r in rr if r['old_status']=='valid_completion' and r['new_status']!='valid_completion'],
        same_output=sum(r['same_output'] for r in paired),same_token_sequence=sum(r['same_token_sequence'] for r in paired),paired_n=len(paired),
        latency={metric:dict(mean=float(np.mean([r[metric] for r in valid])),median=float(np.median([r[metric] for r in valid]))) for metric in ['warm','cold']},
        paired_speedup={metric:float(np.exp(np.mean([np.log(r['old_'+metric]/r[metric]) for r in paired]))) for metric in ['warm','cold']})
    x=summary[m]
    lines += [f'## {m}', '',f"Outcomes: {x['new']}. Joint schema + semantic passes: {x['joint']}/60. Unresolved among valid outputs: {x['semantic_unresolved']}.",
        f"Recovered tasks: {', '.join(x['recovered'])}. Original admission regressions: {x['original_admission_regressions']}.",
        f"On {x['paired_n']} common schema-valid tasks: {x['same_output']} identical outputs, {x['same_token_sequence']} identical prompt/output token sequences. Geometric mean old/new timing ratios: {x['paired_speedup']}.",
        f"Across all current valid completions, mean/median seconds: {x['latency']}.",'']
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(12,4),sharey=True)
statuses=['valid_completion','execution_configuration_rejection','compiler_rejection'];colors=['#179568','#e4b640','#94a3b8'];labels=['Schema-valid output','Context refusal','AOT/compiler refusal']
other=set(r['new_status'] for r in rows)-set(statuses)
for s in sorted(other):statuses.append(s);colors.append('#dc4949');labels.append(s)
for ax,(m,x) in zip(axs,summary.items()):
    left=np.zeros(2)
    for s,c,label in zip(statuses,colors,labels):
        vals=np.array([x['old'].get(s,0),x['new'].get(s,0)]);ax.barh([0,1],vals,left=left,color=c,label=label)
        for i,n in enumerate(vals):
            if n:ax.text(left[i]+n/2,i,str(n),ha='center',va='center')
        left+=vals
    ax.set_yticks([0,1],['Previous 4096-token policy','Per-hole policy + repair']);ax.set_xlim(0,60);ax.set_title(m);ax.set_xlabel('Tasks / 60')
h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.08));fig.suptitle('Admission coverage after per-hole token repair');fig.tight_layout()
for suffix in ['png','svg','pdf']:fig.savefig(OUT/('admission-before-after.'+suffix),bbox_inches='tight',dpi=180)
plt.close(fig)
lines+=['## Limits and next steps','',
'Per-hole allowances and shared-path prompt accounting recover a subset; open-object traversal and nested generic prompt envelopes still cause refusals. No majority-acceptance or formal proof claim. Extend path-sensitive certificates and certify fieldwise distinct-array completion before broadening admission.',
'The initial per-hole patch failed an adversarial whitespace case because C++ local frontiers retained the global cap. That failure is preserved; the corrected native implementation reads the same per-hole caps as Python, and the adapter checks budget equality on every mask. No GPU measurement used that intermediate patch.',
'All timings include schema validation; cold adds schema preparation. Model load/startup and semantic grading are excluded. One measurement per cell; ratios do not establish stable performance. Broader correctness gates remain 3/7.','',
'![Coverage](admission-before-after.png)']
(OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,indent=2))
