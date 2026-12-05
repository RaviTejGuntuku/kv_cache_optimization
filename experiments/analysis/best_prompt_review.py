"""Build read-only, lazy-loaded evidence for strongest observed prompt versions.

Different task sets, scoring methods and decoding configurations are kept separate.
No raw result or automatic score is changed.
"""
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

OUT = Path('experiments/results/20261201_best_prompt_review')
BEST = Path('experiments/results/20261130_prompt_gepa/original60-hidden-seed-qwen8')
HISTORY = Path('experiments/results/20261129_targeted60_l40s')
FEATURE = Path('experiments/results/20261130_feature60_comparison')
V2 = Path('experiments/results/20261130_short_context60_v2')

def read(p): return json.loads(Path(p).read_text())
def slug(s): return quote(s, safe='-_')
def score(row):
    value=row.get('optimizer_semantic') or row.get('semantic_score') or {}
    return value if isinstance(value,dict) else {}
def compact(path,label,review=None,link=None):
    row=read(path)
    identity=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    adjudications=Path('docs/optimization/source_issue_reviews.json')
    issue_reviews=[r for r in read(adjudications) if r['raw_result_sha256']==identity] if adjudications.exists() else []
    category_file=Path('experiments/results/20261201T201857Z__prompt_comparison_tacc_full/analysis/output_categories.json')
    classification=read(category_file)['records'].get(identity) if category_file.exists() else None
    return dict(label=label,system=row.get('system'),status=row.get('status'),schema_valid=row.get('schema_valid'),
        classification=classification,
        issue_reviews=issue_reviews,
        automatic=score(row),review=review,output=row.get('output'),partial_output=row.get('partial_output'),
        prompt=row.get('prompt'),schema=row.get('schema'),original_input=row.get('original_input'),
        calls=[{k:c[k] for k in ('input_text','text','hole','lowering','phase','finish_reason','context_budget') if k in c} for c in row.get('calls',[])],
        source=str(path),raw_result_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        configuration={k:row.get(k) for k in ('decoding','sampling','reasoning','schema_context','generation_interface','condition','repetition')},
        link=link)
def semantic(card):
    r=card.get('review')
    if r and r.get('decision') in ('pass','fail'): return r['decision']
    s=card['automatic'].get('passed')
    return 'pass' if s is True else 'fail' if s is False else 'unknown'
def store(out,cohort,model,task,cards,reference,notes):
    key=hashlib.sha256((cohort+model+task).encode()).hexdigest()[:20]
    path=out/'tasks'/f'{key}.json';path.parent.mkdir(parents=True,exist_ok=True)
    for card in cards:
        summaries=[]
        for call in card['calls']:
            raw=json.dumps(call,ensure_ascii=False).encode()
            name='calls/'+hashlib.sha256(raw).hexdigest()+'.json'
            target=out/name;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():target.write_bytes(raw)
            summaries.append({**{k:call[k] for k in ('hole','phase','finish_reason') if k in call},'evidence_file':name})
        card['calls']=summaries
    value=dict(cohort=cohort,model=model,task=task,cards=cards,reference=reference,notes=notes)
    path.write_text(json.dumps(value,ensure_ascii=False))
    main=cards[0]
    return dict(task=task,model=model,file=f'tasks/{key}.json',status=main['status'],schema=main['schema_valid'],
        semantic=semantic(main),automatic=main['automatic'].get('passed'),baseline_better=semantic(main)=='fail' and any(semantic(c)=='pass' for c in cards[1:] if c['system']!='ours'),
        version_regression=any(c['label'].startswith('V2') and semantic(main)=='pass' and semantic(c)=='fail' for c in cards),
        methods=[dict(label=c['label'],semantic=semantic(c),schema=c['schema_valid'],reviewable=bool(c.get('output')),categories=(c.get('classification') or {}).get('categories',[])) for c in cards])
def review_link(cohort,model,task):
    return '/feature60-review#cohort='+cohort+'&model='+quote(model,safe='')+'&cache=resident&task='+quote(task,safe='')
def build(out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    taskset={t['id']:t for t in read('experiments/specs/targeted_semantic60/tasks.json')['tasks']}
    reviews={r['task_id']:r for r in read(BEST/'source_review.json')['decisions']}
    historical={}
    manifest=read(BEST/'manifest.json')
    for path in HISTORY.glob('shard-*/manifest.json'):
        old=read(path)
        if old.get('model')!=manifest.get('model') or old.get('task_manifest_sha256')!=manifest.get('task_manifest_sha256'):
            raise ValueError('Historical controls differ in model or task manifest')
    for p in HISTORY.glob('shard-*/rep-2/evaluations/*__resident.json'):
        r=read(p);key=(r['id'],r['system'])
        if key in historical:raise ValueError('Duplicate historical cell: '+str(key))
        historical[key]=p
    rows=[]
    for p in sorted(BEST.glob('documents/*/result.json')):
        r=read(p);tid=r['id'];review=reviews.get(tid)
        if review and review['raw_result_sha256']!=hashlib.sha256(p.read_bytes()).hexdigest():raise ValueError('Stale source review')
        cards=[compact(p,'Best reviewed prompt · ours',review,'/gepa-report/original60-hidden-seed-qwen8-'+p.parent.name+'.html')]
        for sys,label in [('xgrammar_ordered','Historical XGrammar'),('unconstrained','Historical unconstrained'),('ours','Historical ours')]:
            if (tid,sys) in historical:cards.append(compact(historical[tid,sys],label))
        rows.append(store(out,'original60','Qwen/Qwen3-8B',tid,cards,taskset[tid].get('reference'),[
            'Best observed source-reviewed original60 version: unchanged typed seed, schema hidden, greedy. This is not evidence that GEPA improved the seed.',
            'Historical controls use repetition 2 / resident from an older sampled run. Model outputs are useful diagnostic evidence, not a controlled prompt-only or timing comparison.',
            'Automatic and source-reviewed verdicts are separate. Historical baseline scores have not received identical complete source review.']))
    original=dict(id='original60',title='Original 60 · strongest reviewed version',description='Qwen3-8B · typed seed · schema hidden. 38 source-reviewed passes, 19 failures, 1 unresolved and 2 compiler rejections. Automatic: 32 passes / 18 failures / 10 unscored, including 2 without documents.',
        evidence='Strongest observed reviewed original60 result; not a global ranking across different task sets.',rows=rows,
        examples=['M-eval-179','T03','M-eval-364','M-eval-219','B-kb_451_Normalized','B-kb_97_Normalized'])
    tasks={t['id']:t for t in read('experiments/specs/feature_coverage60_candidate/tasks.json')['tasks']}
    v2rows=read(V2/'semantic_sweep.json')['rows'];v2={(r['model'],r['id'],r['system']):V2/r['raw_result'] for r in v2rows if r['condition'] in ('resident','uncached')}
    feature=[]
    for report in read(FEATURE/'report/summary.json'):
        if report['phase']!='MAIN':continue
        model=report['manifest']['model'];selected={(r['id'],r['system']):Path(r['source']) for r in report['rows'] if r['condition']=='resident'}
        for (tid,sys),path in selected.items():
            if sys!='ours':continue
            cards=[compact(path,'Earlier prompt · ours',link=review_link('earlier',model,tid))]
            if (tid,'xgrammar_ordered') in selected:cards.append(compact(selected[tid,'xgrammar_ordered'],'Same-run XGrammar',link=review_link('earlier',model,tid)))
            for other,label in [('ours','V2 independent prompt · ours'),('unconstrained','V2 unconstrained')]:
                if (model,tid,other) in v2:cards.append(compact(v2[model,tid,other],label,link=review_link('v2',model,tid)))
            feature.append(store(out,'feature60',model,tid,cards,tasks[tid].get('reference'),[
                'Different corpus from original60. The earlier prompt has more automatic semantic passes than v2 on each model among the saved complete/partial comparisons.',
                'Earlier run did not include unconstrained: the displayed plain output is explicitly from v2. Never treat these columns as one contemporaneous experiment.',
                'Qwen3-14B earlier ours: 33/60 automatic passes; Qwen3-8B 26/60; Mistral7 14/60; Nemo12B 8/60. Scores are not all source-adjudicated.']))
    second=dict(id='feature60',title='Feature 60 · earlier prompt versus v2',description='Earlier prompt: Qwen14 33/60 automatic passes; Qwen8 26/60; Mistral7 14/60; Nemo12B 8/60. V2 is a frozen partial snapshot. Select a model; compare failures or regressions within the same task set.',evidence='Automatic-score comparison; do not compare these counts to original60 reviewed counts.',rows=feature,examples=['mdonigian-eval-052','mdonigian-eval-120','mdonigian-eval-319'])
    result=dict(cohorts=[original,second],scope='Development-exposed evidence. No held-out claim, no re-scoring, no invented missing output.')
    (out/'report.json').write_text(json.dumps(result,ensure_ascii=False))
    return result
if __name__=='__main__':
    x=build();print([(c['id'],len(c['rows'])) for c in x['cohorts']])
