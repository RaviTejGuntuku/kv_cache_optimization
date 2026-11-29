"""Build website data and figures from synced measurements, never remote hosts."""
import csv,json,statistics,collections,argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from implementation.prepared_schema import artifact_json
from experiments.analysis.targeted60_adjudication import apply_review, load_reviews
SYSTEMS=['ours','xgrammar_ordered','llguidance','unconstrained']
LABELS={'ours':'Ours','xgrammar_ordered':'XGrammar ordered','llguidance':'llguidance','unconstrained':'Unconstrained'}
COLORS=['#17856c','#4f77b4','#e39639','#a44e71']

def stats(v):
 return dict(median=statistics.median(v),min=min(v),max=max(v),n=len(v)) if v else dict(median=None,min=None,max=None,n=0)
def main(root):
 reviews=load_reviews()
 out=root/'report';(out/'tasks').mkdir(exist_ok=True)
 tasks=json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
 table=list(csv.DictReader((out/'evaluations.csv').open()));by_source={r['source']:r for r in table}
 semantics={r['source']:r['semantic_score'] for r in json.loads((out/'semantic_scores.json').read_text())}
 grouped=collections.defaultdict(list);raw_count=0;generation_count=0
 for f in sorted(root.glob('shard-*/rep-*/evaluations/*.json')):
  r=json.loads(f.read_text());source=str(f.relative_to(root));meta=by_source[source];raw_count+=1;generation_count+=r.get('generation_ran') is True
  calls=[]
  for c in r.get('calls',[]):
   m=c.get('mask_metrics',{})
   calls.append(dict(hole=c.get('hole'),prompt=c.get('input_text',''),output=c.get('text',''),mask_metrics=m))
  p=r.get('preparation',{})
  grouped[r['id']].append(dict(system=r['system'],condition=r['condition'],repetition=r['repetition'],status=r['status'],semantic_score=apply_review(r['id'],r['system'],r.get('output',''),semantics[source],reviews),automated_semantic_score=semantics[source],timing=r.get('timing',{}),timing_excluded=meta['timing_excluded_launch_overlap']=='True',output=r.get('output',''),partial_output=r.get('partial_output',''),error=r.get('error'),validation_errors=r.get('validation_errors',[]),preparation={k:v for k,v in p.items() if k not in ('cpu_memory',)},generated_tokens=r.get('generated_tokens'),calls=calls,prompt=r.get('prompt'),mask_metrics=r.get('mask_metrics',{}),source=source))
 entries=[];outcomes=[];sem=[];simple={'valid_completion':'valid','not_run_known_rejection':'rejected','compiler_rejection':'rejected','not_run_known_loop':'timeout','generation_deadline':'timeout','schema_invalid':'schema_invalid','invalid_json':'invalid_json','interrupted':'interrupted'}
 for task in tasks:
  identity=task['id'];records=grouped[identity];ss={}
  for s in SYSTEMS:
   rr=[r for r in records if r['system']==s];representative=next(r for r in rr if r['condition']=='resident' and r['repetition']==2)
   ss[s]=dict(status=representative['status'],semantic=representative['semantic_score']['status'])
   for condition in ['cold','resident']:
    clean=[r['timing']['output_latency_seconds'] for r in rr if r['condition']==condition and r['status']=='valid_completion' and not r['timing_excluded']]
    ss[s][condition]=stats(clean)
  entries.append(dict(id=identity,stratum=task['stratum'],systems=ss))
  (out/'tasks'/f'{identity}.json').write_text(artifact_json(dict(id=identity,schema=task['schema'],input=task['input'],reference=task['reference'],stratum=task['stratum'],records=records)))
 for s in SYSTEMS:
  c=collections.Counter(simple.get(t['systems'][s]['status'],'interrupted') for t in entries)
  outcomes.append(dict(system=s,**{k:c[k] for k in ['valid','rejected','timeout','schema_invalid','invalid_json','interrupted']}))
  c=collections.Counter()
  for t in entries:
   x=t['systems'][s]
   if x['status'] not in ('valid_completion','schema_invalid') and x['semantic']=='unscored':c['no_document']+=1
   else:c[{'semantic_pass':'pass','semantic_fail':'fail','unscored':'review'}[x['semantic']]]+=1
  sem.append(dict(system=s,**{k:c[k] for k in ['pass','fail','review','no_document']}))
 shared=[t for t in entries if all(t['systems'][s][c]['n'] for s in SYSTEMS[:2] for c in ['cold','resident'])]
 comparison=dict(shared_tasks=len(shared),rows=[dict(system=s,**{f'{c}_{agg}':getattr(statistics,agg)(t['systems'][s]['resident' if c=='cached' else 'cold']['median'] for t in shared) for c in ['cold','cached'] for agg in ['mean','median']}) for s in SYSTEMS[:2]],cached_wins=sum(t['systems']['ours']['resident']['median']<t['systems']['xgrammar_ordered']['resident']['median'] for t in shared),cold_wins=sum(t['systems']['ours']['cold']['median']<t['systems']['xgrammar_ordered']['cold']['median'] for t in shared))
 notes=['Semantic adjudication now judges source-answer correctness independently of schema conformance, including inspected malformed output. User judgments and subsequent source-audit decisions are retained with provenance; superseded decisions remain in the review manifest. This is a development audit, not blinded publication scoring.','60 targeted upstream tasks; not a representative random sample. Selection was informed by earlier development, not these measured outcomes.','Three same-seed timing repetitions per task/system/cache condition, not retries or independent accuracy samples. Known rejections and confirmed loops are skipped explicitly.','Outcome and semantic charts use repetition 3 resident status once per task. Known-loop and rejection skips inherit their recorded earlier cause. All repetitions remain inspectable.','Latency uses schema-valid completions only; independent validation and semantic scoring excluded. Median/min/max use available clean repetitions; failed/skipped records are never counted as fast completions.','Two interrupted records from a launch incident are preserved. Overlapping timing windows are excluded. See each record’s exclusion flag and sample count.','Semantic scoring is conservative source/reference fact agreement, not a complete semantic oracle. Ambiguous prose requires review. Corrected v2 scoring is applied uniformly offline, with original v1 scores retained in raw files.','Cached means a resident compiled artifact; no cross-document KV reuse. Our KV is preserved between holes within each document.','Measurements include per-token mask-mass instrumentation. Removed mass is diagnostic, not a causal proof of model quality or looping.']
 examples=[dict(id='T14',label='Largest cached speedup',explanation='Inspect the 2.05× schema-valid latency win and semantic scores separately.'),dict(id='M-eval-052',label='Reuse benefit',explanation='Substantial cold preparation cost; cached execution is faster than XGrammar. llguidance rejects.'),dict(id='B-kb_859_Normalized',label='A clear latency loss',explanation='Our many model decisions outweigh saved output tokens. Inspect hole prompts and answers.'),dict(id='B-kb_1028_Normalized',label='Baseline loops',explanation='Inspect original cutoff output and masks. Later loop repetitions were skipped, not rerun.'),dict(id='M-eval-290',label='Schema violation versus valid completion',explanation='Inspect XGrammar validation errors and our output under the same schema.'),dict(id='M-eval-284',label='Our compiler rejection',explanation='An implementation coverage gap remains: applicator sibling intersection pending.'),dict(id='B-o60293',label='Schema-valid but factually wrong',explanation='Inspect our truncated cipher list and omitted source facts. Corrected semantic scoring retains definite failures.')]
 payload=dict(metadata=dict(model='Qwen3-8B',reasoning=False,mask_mode=2,records=raw_count,generation_records=generation_count,tasks=60,repetitions=3,gpus='4 × L40S',timing_excluded=sum(r['timing_excluded_launch_overlap']=='True' for r in table)),outcomes=outcomes,semantics=sem,comparison=comparison,tasks=entries,examples=examples,notes=notes)
 (out/'website.json').write_text(json.dumps(payload,indent=2)+'\n')
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(1,2,figsize=(13,4.4),layout='constrained')
 for ax,records,keys,labels,colors,title in [(axes[0],outcomes,['valid','schema_invalid','invalid_json','timeout','rejected','interrupted'],['Schema-valid','Schema-invalid','Invalid JSON','Timeout','Rejected','Interrupted'],['#17856c','#b94764','#e79231','#5179b8','#a5afbc','#8364a0'],'Schema conformance and completion'),(axes[1],sem,['pass','fail','review','no_document'],['Fact check passed','Fact check failed','Needs review','No scored document'],['#17856c','#b94764','#e7b445','#a5afbc'],'Semantic checks + source-answer review')]:
  left=[0]*4
  for key,label,color in zip(keys,labels,colors):
   vals=[r[key] for r in records];ax.barh(range(4),vals,left=left,color=color,label=label)
   for i,(v,l) in enumerate(zip(vals,left)):
    if v:ax.text(l+v/2,i,str(v),ha='center',va='center',fontsize=10,color='white' if key not in ['review','rejected','no_document'] else '#172632')
   left=[l+v for l,v in zip(left,vals)]
  ax.set(yticks=range(4),yticklabels=[LABELS[s] for s in SYSTEMS],xlim=(0,60),xlabel='Tasks (60 per system)',title=title);ax.invert_yaxis();ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,fontsize=8)
 fig.savefig(out/'outcome.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
 for j,s in enumerate(SYSTEMS[:2]):
  vals=[statistics.mean(t['systems'][s][c]['median'] for t in shared) for c in ['cold','resident']];ax.bar([i+j*.35 for i in range(2)],vals,width=.35,label=LABELS[s],color=COLORS[j])
  for i,v in enumerate(vals):ax.text(i+j*.35,v+.15,f'{v:.2f}s',ha='center')
 ax.set(xticks=[.175,1.175],xticklabels=['Cold compilation + generation','Resident artifact + generation'],ylabel='Mean of per-task median latency (seconds)',title=f'Same {len(shared)} schema-valid tasks; validation excluded');ax.legend();fig.savefig(out/'latency.png',dpi=180);plt.close(fig)
 # Validity-by-latency curves retain all 60 tasks in the denominator.
 fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained',sharey=True)
 for ax,condition,title in zip(axes,['cold','resident'],['Cold: compilation + setup + generation','Cached: resident artifact + setup + generation']):
  for system,color in zip(SYSTEMS,COLORS):
   times=sorted(t['systems'][system][condition]['median'] for t in entries if t['systems'][system]['status']=='valid_completion' and t['systems'][system][condition]['n'])
   x=[0]+times+[max(60,max(times,default=0)*1.05)]
   y=[0]+[100*i/60 for i in range(1,len(times)+1)]+[100*len(times)/60]
   ax.step(x,y,where='post',label=f'{LABELS[system]} ({len(times)}/60)',color=color,lw=2)
  ax.set(xlabel='Output latency (seconds)',title=title,ylim=(0,103),xlim=(0,60));ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=9)
 axes[0].set_ylabel('Tasks producing schema-valid JSON within latency (%)')
 fig.suptitle('All four systems: schema conformance versus latency')
 fig.savefig(out/'validity_latency.png',dpi=180);plt.close(fig)
 all_shared=[t for t in entries if all(t['systems'][s][c]['n'] for s in SYSTEMS for c in ['cold','resident'])]
 fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
 for j,system in enumerate(SYSTEMS):
  vals=[statistics.mean(t['systems'][system][c]['median'] for t in all_shared) for c in ['cold','resident']]
  ax.bar([i+j*.19 for i in range(2)],vals,width=.18,color=COLORS[j],label=LABELS[system])
  for i,v in enumerate(vals):ax.text(i+j*.19,v+.12,f'{v:.2f}s',ha='center',fontsize=9)
 ax.set(xticks=[.285,1.285],xticklabels=['Cold','Cached'],ylabel='Mean of per-task median latency (seconds)',title=f'Same {len(all_shared)} shared-valid tasks across all four systems')
 ax.legend();fig.savefig(out/'latency_all_four.png',dpi=180);plt.close(fig)
 ordered=sorted(shared,key=lambda t:t['systems']['xgrammar_ordered']['resident']['median']/t['systems']['ours']['resident']['median'])
 fig,ax=plt.subplots(figsize=(11,10),layout='constrained');ratios=[t['systems']['xgrammar_ordered']['resident']['median']/t['systems']['ours']['resident']['median'] for t in ordered]
 ax.barh(range(len(ordered)),ratios,color=['#17856c' if v>1 else '#b94764' for v in ratios]);ax.axvline(1,color='#27384a',ls='--');ax.set(yticks=range(len(ordered)),yticklabels=[t['id'] for t in ordered],xlabel='Cached speedup: XGrammar time / our time (above 1 = ours faster)',title='Per-task median speedup; schema-valid outputs, not necessarily semantic passes');ax.tick_params(axis='y',labelsize=8);fig.savefig(out/'speedup.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
 for t in shared:
  raw=grouped[t['id']];vals={s:[r for r in raw if r['system']==s and r['condition']=='resident' and r['status']=='valid_completion' and not r['timing_excluded']] for s in SYSTEMS[:2]}
  a=statistics.median(r['generated_tokens'] for r in vals['ours']);b=statistics.median(r['generated_tokens'] for r in vals['xgrammar_ordered']);calls=statistics.median(len(r['calls']) for r in vals['ours']);speed=t['systems']['xgrammar_ordered']['resident']['median']/t['systems']['ours']['resident']['median']
  ax.scatter(b/max(a,1),speed,s=20+calls*3,c='#17856c' if speed>1 else '#b94764',alpha=.65)
 ax.axhline(1,ls='--',color='gray');ax.set(xlabel='Generated-token ratio: XGrammar / ours',ylabel='Cached speedup: XGrammar / ours',title='Token savings do not always become latency savings\nCircle area grows with our hole-call count; descriptive association');fig.savefig(out/'mechanism.png',dpi=180);plt.close(fig)
 print(json.dumps(dict(tasks=len(entries),records=raw_count,shared=len(shared),cached_wins=comparison['cached_wins'],timing_excluded=payload['metadata']['timing_excluded'])))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
