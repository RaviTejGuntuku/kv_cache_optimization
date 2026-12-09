"""Reproduce local analysis of the frozen December 9 two-Qwen cohort."""
import csv
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'experiments/results/schemamason-preparation-fix-20261209'
OUT = ROOT / 'analysis'
OUT.mkdir(exist_ok=True)
MODELS = ['qwen8b', 'qwen4b']
SYSTEMS = ['ours', 'xgrammar_any_order', 'llguidance', 'unconstrained']
NAMES = dict(zip(SYSTEMS, ['SchemaMason', 'XGrammar', 'llguidance', 'Unconstrained']))
COLORS = dict(zip(SYSTEMS, ['#2563eb', '#8b5cf6', '#d97706', '#64748b']))
STATUS = ['valid_completion', 'execution_configuration_rejection', 'compiler_rejection', 'schema_invalid', 'invalid_json', 'generation_deadline']
LABELS = ['Schema-valid output', 'Context admission rejection', 'AOT/compiler rejection', 'Schema-invalid JSON', 'Invalid JSON', 'Generation deadline']
SCOLORS = ['#179568', '#e4b640', '#94a3b8', '#dc4949', '#9f2461', '#7c3aed']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
rows=[]; verification={}
for model in MODELS:
    base=ROOT/'raw'/model
    hashes=json.loads((base/'SHA256.json').read_text())
    mismatch=[name for name,sha in hashes.items() if not (base/name).is_file() or hashlib.sha256((base/name).read_bytes()).hexdigest()!=sha]
    assert not mismatch, mismatch
    verification[model]={'files':len(hashes),'mismatches':mismatch}
    for p in sorted((base/'full/evaluations').glob('*/result.json')):
        d=json.loads(p.read_text()); t=d.get('timing',{}); c=d.get('components',{})
        status=d['status']
        if status=='preparation_failure' and d.get('error_type')=='CompletionUncertified' and d.get('error')=='TOKEN_FIELDWISE_COMPLETION_UNCERTIFIED':
            assert d.get('generation_ran') is False
            status='compiler_rejection'
        prep=t.get('schema_preparation_seconds',d.get('preparation_seconds'))
        warm=t.get('validated_request_seconds'); output=t.get('resident_request_seconds')
        rows.append(dict(model=model,task=d['id'],system=d['system'],status=status,original_status=d['status'],
            semantic=d.get('semantic_score',{}).get('passed'),semantic_status=d.get('semantic_score',{}).get('status'),
            joint_valid=d.get('joint_valid') is True,prep=prep,warm=warm,cold=(warm+prep if warm is not None and prep is not None else None),
            output_warm=output,output_cold=t.get('output_latency_seconds'),
            validation=t.get('validation_seconds'),decode_gpu=c.get('final_decode_gpu_seconds'),prefill_gpu=c.get('final_prefill_gpu_seconds'),
            mask_cpu=c.get('mask_host_seconds'),accept_cpu=c.get('accept_host_seconds'),
            generation_ran=d.get('generation_ran'),error=d.get('error',str(d.get('detail',''))),
            validation_errors=d.get('validation_errors',[]),semantic_issues=d.get('semantic_score',{}).get('issues',[]),source=str(p.relative_to(ROOT)),
            required_context_tokens=d.get('context_certificate',{}).get('required_context_tokens')))
assert len(rows)==480
assert len({(r['model'],r['task'],r['system']) for r in rows})==480
for m in MODELS:
    for s in SYSTEMS:assert sum(r['model']==m and r['system']==s for r in rows)==60
(OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
with (OUT/'cells.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'cells.json').write_text(json.dumps(rows,indent=2)+'\n')

def select(model,system,valid=False):
    return [r for r in rows if r['model']==model and r['system']==system and (not valid or r['status']=='valid_completion')]
def stats(values):
    a=[v for v in values if v is not None]
    return dict(n=len(a),mean=float(np.mean(a)) if a else None,median=float(np.median(a)) if a else None)
summary=[]
for m in MODELS:
    for s in SYSTEMS:
        rs=select(m,s);v=select(m,s,True)
        summary.append(dict(model=m,system=s,outcomes=dict(Counter(r['status'] for r in rs)),joint=sum(r['joint_valid'] for r in rs),
            semantic_pass_schema_valid=sum(r['semantic'] is True for r in v),semantic_fail_schema_valid=sum(r['semantic'] is False for r in v),
            semantic_unresolved_schema_valid=sum(r['semantic'] is None for r in v),
            warm=stats(r['warm'] for r in v),cold=stats(r['cold'] for r in v),prep=stats(r['prep'] for r in v)))
matched=[]
for m in MODELS:
    ours={r['task']:r for r in select(m,'ours',True)}
    for s in SYSTEMS[1:]:
        baseline={r['task']:r for r in select(m,s,True)}; ids=sorted(ours.keys() & baseline.keys())
        for metric in ['warm','cold']:
            a=[ours[i][metric] for i in ids];b=[baseline[i][metric] for i in ids]
            ratios=[y/x for x,y in zip(a,b)]
            matched.append(dict(model=m,baseline=s,metric=metric,tasks=ids,n=len(ids),ours=stats(a),baseline_stats=stats(b),
                geometric_mean_speedup=float(np.exp(np.mean(np.log(ratios)))) if ratios else None,
                ours_faster=sum(x<y for x,y in zip(a,b))))
(OUT/'summary.json').write_text(json.dumps(dict(summary=summary,matched=matched),indent=2)+'\n')
pdf=PdfPages(OUT/'all-graphs.pdf'); figures=[]
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight');fig.savefig(OUT/(name+'.svg'),bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig);figures.append(name)
fig,axs=plt.subplots(1,2,figsize=(14,5),sharey=True)
for ax,m in zip(axs,MODELS):
    left=np.zeros(4)
    for status,label,col in zip(STATUS,LABELS,SCOLORS):
        vals=np.array([sum(r['status']==status for r in select(m,s)) for s in SYSTEMS])
        ax.barh(range(4),vals,left=left,color=col,label=label)
        for i,n in enumerate(vals):
            if n:ax.text(left[i]+n/2,i,str(n),ha='center',va='center',fontsize=9,color='white' if status in ['valid_completion','schema_invalid','invalid_json','generation_deadline'] else '#172033')
        left+=vals
    ax.set_yticks(range(4),[NAMES[s] for s in SYSTEMS]);ax.set_ylim(3.6,-.6);ax.set_xlim(0,60);ax.set_xlabel('Tasks (60 scheduled per method)');ax.set_title(m.replace('qwen','Qwen3-').upper())
fig.suptitle('Completion coverage: rejections are not successful outputs',fontsize=16)
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.08));fig.tight_layout();save(fig,'01-outcomes')
fig,axs=plt.subplots(1,2,figsize=(14,5),sharey=True)
for ax,m in zip(axs,MODELS):
    left=np.zeros(4)
    for key,label,col in [('joint','Schema + semantics pass','#179568'),('semantic_fail_schema_valid','Schema-valid, semantic fail','#dc4949'),('semantic_unresolved_schema_valid','Schema-valid, unresolved','#e4b640'),('other','No schema-valid output','#cbd5e1')]:
        ss=[next(x for x in summary if x['model']==m and x['system']==s) for s in SYSTEMS]
        vals=np.array([(60-x['outcomes'].get('valid_completion',0)) if key=='other' else x[key] for x in ss])
        ax.barh(range(4),vals,left=left,color=col,label=label)
        for i,n in enumerate(vals):
            if n:ax.text(left[i]+n/2,i,str(n),ha='center',va='center',fontsize=9)
        left+=vals
    ax.set_yticks(range(4),[NAMES[s] for s in SYSTEMS]);ax.set_ylim(3.6,-.6);ax.set_xlim(0,60);ax.set_xlabel('Tasks; denominator includes all rejections and failures');ax.set_title(m)
fig.suptitle('Semantic validity: frozen revised60-facts-v1 rubric',fontsize=16)
h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=2,bbox_to_anchor=(.5,-.08));fig.tight_layout();save(fig,'02-semantics')
fig,axs=plt.subplots(2,2,figsize=(13,8))
for mi,m in enumerate(MODELS):
    for j,metric in enumerate(['warm','cold']):
        ax=axs[mi,j];ss=[next(x for x in summary if x['model']==m and x['system']==s) for s in SYSTEMS];x=np.arange(4)
        ax.bar(x-.18,[v[metric]['mean'] for v in ss],.36,label='Mean',color='#2563eb');ax.bar(x+.18,[v[metric]['median'] for v in ss],.36,label='Median',color='#7dd3fc')
        ax.set_xticks(x,[NAMES[s]+'\nn='+str(v[metric]['n']) for s,v in zip(SYSTEMS,ss)]);ax.set_ylabel('Seconds');ax.set_title(m+' — '+('Precompiled + validation' if metric=='warm' else 'Compilation + request + validation'));ax.legend()
fig.suptitle('Schema-valid completions only — different task sets; not a speedup comparison',fontsize=13);fig.tight_layout();save(fig,'03-latency-means-medians')
fig,axs=plt.subplots(1,2,figsize=(13,5),sharey=True)
for ax,m in zip(axs,MODELS):
    x=np.arange(3)
    for off,metric,col in [(-.18,'warm','#2563eb'),(.18,'cold','#d97706')]:
        ms=[next(v for v in matched if v['model']==m and v['baseline']==s and v['metric']==metric) for s in SYSTEMS[1:]]
        vals=[v['geometric_mean_speedup'] for v in ms];ax.bar(x+off,vals,.36,color=col,label='Precompiled' if metric=='warm' else 'Including compilation')
        for i,v in enumerate(vals):ax.text(i+off,v,f'{v:.2f}×',ha='center',va='bottom',fontsize=9)
    ax.set_xticks(x,[NAMES[s]+'\nn='+str(next(v['n'] for v in matched if v['model']==m and v['baseline']==s)) for s in SYSTEMS[1:]]);ax.axhline(1,color='#555',ls='--');ax.set_title(m);ax.set_ylabel('Baseline time / SchemaMason time\nGeometric mean; above 1 favors SchemaMason');ax.legend()
fig.suptitle('Matched schema-valid tasks only — small admitted subset, not whole-suite superiority',fontsize=13);fig.tight_layout();save(fig,'04-matched-speedup')
fig,axs=plt.subplots(1,2,figsize=(14,5))
keys=['prep','warm','decode_gpu','prefill_gpu','mask_cpu','validation'];knames=['Compilation','Request + validation','GPU decode','GPU prefill','CPU mask','Validation']
for ax,m in zip(axs,MODELS):
    for i,s in enumerate(SYSTEMS):
        rs=select(m,s,True);vals=[stats(r[k] for r in rs)['mean'] or 0 for k in keys]
        ax.plot(range(len(keys)),vals,marker='o',label=NAMES[s],color=COLORS[s])
    ax.set_yscale('symlog',linthresh=.01);ax.set_xticks(range(len(keys)),knames,rotation=25,ha='right');ax.set_ylabel('Mean seconds (symlog scale)');ax.set_title(m);ax.legend()
fig.suptitle('Measured costs on schema-valid outputs: overlapping timers, do not sum',fontsize=14);fig.tight_layout();save(fig,'05-bottlenecks')
# Every task remains visible. Refusals and failed outputs have explicit marks, not a zero latency.
for m in MODELS:
    tasks=sorted({r['task'] for r in rows if r['model']==m});idx={(r['task'],r['system']):r for r in rows if r['model']==m}
    for metric in ['warm','cold']:
        fig,ax=plt.subplots(figsize=(13,20));ys=np.arange(len(tasks))
        for j,s in enumerate(SYSTEMS):
            off=(j-1.5)*.18
            for i,task in enumerate(tasks):
                r=idx[task,s]
                if r['status']=='valid_completion':ax.scatter(r[metric],i+off,color=COLORS[s],s=18,label=NAMES[s] if i==0 else None)
                else:
                    mark='R' if r['status'] in ['compiler_rejection','execution_configuration_rejection'] else ('T' if r['status']=='generation_deadline' else 'F')
                    ax.text(.004*(1+j*.6),i+off,mark,fontsize=6,color=COLORS[s],ha='center',va='center')
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0],[0],marker='o',ls='',color=COLORS[s],label=NAMES[s]) for s in SYSTEMS],loc='upper right')
        ax.set_xscale('log');ax.set_xlim(.002,1000);ax.set_yticks(ys,tasks,fontsize=8);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        ax.set_xlabel('Seconds, log scale. R = rejected; T = deadline; F = invalid output (letters are not timings)')
        ax.set_title(m+' — all 60 tasks — '+('precompiled request + validation' if metric=='warm' else 'compilation + request + validation')+'\nOne measurement per cell; no per-task mean/median estimate');fig.tight_layout();save(fig,f'per-task-{m}-{metric}')
pdf.close()
# Report and local browser dashboard.
lines=['# SchemaMason final two-Qwen results — December 9, 2026','',
'480/480 scheduled cells completed. Both GPU workers exited 0; both pods confirmed EXITED. Raw artifacts were synced to this Mac and SHA256-verified again before this analysis.','',
'## Main finding','',
'SchemaMason produced schema-valid JSON on 8/60 tasks per model and refused 52/60 before generation: 45 context-admission refusals, four token-certification coverage refusals, and three compiler rejections. No observed SchemaMason invalid outputs or generation deadlines. This is evidence on the admitted subset, not a formal termination proof or broad admission coverage.','',
'## Outcome and semantic counts','',
'| Model | Method | Schema valid / 60 | Schema + semantics / 60 | Semantic fail among valid | Unresolved among valid |','|---|---|---:|---:|---:|---:|']
for x in summary:lines.append(f"| {x['model']} | {NAMES[x['system']]} | {x['outcomes'].get('valid_completion',0)} | {x['joint']} | {x['semantic_fail_schema_valid']} | {x['semantic_unresolved_schema_valid']} |")
lines+=['','Semantic results use the frozen revised60-facts-v1 rubric. Historical manual passes were not transferred to new outputs. Refusals and unscorable outputs are not semantic successes.','',
'## Latency definitions and limits','',
'- Precompiled end-to-end = validated_request_seconds: per-request initialization, admission, generation, and schema validation with a prepared schema.','- Compilation-inclusive end-to-end = schema_preparation_seconds + validated_request_seconds. Model loading, process startup, vocabulary export and semantic grading are excluded from both. These are request-level timings, not process-cold startup.','- Both are derived from one instrumented execution, not independent cold/warm repeated trials. One attempt per cell: no confidence intervals or per-task stability claim. Means and medians are across tasks.','- Main latency summaries exclude rejections and invalid outputs. Matched speedups intersect schema-valid task IDs per model/method; semantic equivalence is not guaranteed. All failed/rejected cells remain in cells.csv and the dashboard.','- GPU event timers and host wall timers overlap. Bottleneck plots deliberately do not stack or sum them.','',
'## Matched comparisons','',
'| Model | Baseline | Timing | Matched tasks | Geometric mean speedup | SchemaMason faster |','|---|---|---|---:|---:|---:|']
for x in matched:lines.append(f"| {x['model']} | {NAMES[x['baseline']]} | {x['metric']} | {x['n']} | {x['geometric_mean_speedup']:.3f}× | {x['ours_faster']}/{x['n']} |")
lines+=['','These ratios compare current methods, not pre-optimization versus post-optimization SchemaMason. No complete matched before/after cohort exists here. The separate preparation pilot observed slow preparation fall from roughly 338–472 seconds to 22–32 seconds with identical token bounds, but hosts were not a controlled matched pair.','',
'## Remaining problems and next steps','',
'1. Admission coverage: audit the 45 context certificates per model. Extremely conservative upper bounds are not proofs of infeasibility. Tighten tokenizer-aware reachable-path bounds without changing prompts or admitting an uncertified request.','2. Four distinct-array tasks per model: extend token completion certification for fieldwise exclusions and stress-test every reachable branch before broadening admission.','3. Baseline schema failures: inspect per-task validator errors, including XGrammar warnings about approximating overlapping oneOf as anyOf. Those warnings are a hypothesis for some failures, not a verified explanation for every case.','4. Generation deadlines: retain all six censored observations. Repetition/whitespace early stopping was not enabled in this cohort.','5. Performance stability: rerun matched admitted tasks with repeated timings before claiming stable speedup. This report does not claim whole-suite state-of-the-art superiority.','',
'Broader correctness gates remain 3/7. Local reporting correction changes eight typed certification refusals to compiler_rejection; original status, reason, and source remain available in cells.csv. Raw files are unchanged.','',
'## Graphs','']
for name in figures:lines.append(f'![{name}]({name}.png)\n')
lines += ['','## Runtime bottleneck','',
'On the eight SchemaMason completions per model, mean compilation is 4.48s (8B) / 4.43s (4B), and mean precompiled validated request is 6.35s / 6.37s. Mean CPU mask time is 1.92s / 1.90s. The slowest admitted task, M-eval-140, takes about 14.7s per model, including 7.27s / 7.11s of CPU masking. Prioritize caching/precomputing reachable mask work without changing token choices; verify token-for-token equivalence before a rerun. Baseline successful-output timings are predominantly GPU decode, but these per-method averages cover different task sets.','',
'## Schema-invalid output details','',
'| Model | Method | Task | Validator findings |','|---|---|---|---|']
for r in rows:
    if r['status']=='schema_invalid':
        findings='; '.join(e.get('keyword','')+': '+e.get('message','') for e in r['validation_errors']).replace('|','\\|').replace('\n',' ')
        lines.append(f"| {r['model']} | {NAMES[r['system']]} | {r['task']} | {findings} |")
(OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
body=''.join(f'<h2>{html.escape(name)}</h2><a href="{name}.svg"><img src="{name}.png" style="max-width:100%"></a>' for name in figures)
headers=['Model','Task','Method','Outcome','Semantic','Precompiled s','With compilation s','Reason / semantic issues']
table='<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'
for r in rows:
    values=[r['model'],r['task'],NAMES[r['system']],r['status'],r['semantic_status'],round(r['warm'],3) if r['warm'] is not None else '',round(r['cold'],3) if r['cold'] is not None else '',str(r['error'])+' '+json.dumps(r['validation_errors'])+' '+json.dumps(r['semantic_issues'])]
    table+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>'
table+='</tbody></table>'
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SchemaMason final results</title><style>body{font:16px system-ui;margin:32px auto;max-width:1400px;padding:24px;color:#172033}table{border-collapse:collapse;font-size:12px}td,th{padding:7px;border:1px solid #ddd;text-align:left;overflow-wrap:anywhere}th{position:sticky;top:0;background:#e8edf4}input{padding:12px;width:60%}</style><h1>SchemaMason — final two-Qwen results</h1><p>480 cells. Strict determinism, BF16, greedy seed 0. One timing per cell. Both pods stopped; raw files SHA256 verified.</p><p><b>SchemaMason: 8/60 schema-valid outputs per model; 52/60 pre-generation refusals. Zero observed runtime failures on its admitted subset.</b></p><p><a href="RESULTS.md">Full report and limitations</a> · <a href="all-graphs.pdf">All graphs PDF</a> · <a href="cells.csv">All cells CSV</a></p>'+body+'<h2>All 480 outcomes, including failures</h2><input id="filter" placeholder="Filter by task, model, method, outcome or reason">'+table+'<script>document.querySelector("#filter").oninput=e=>{for(const r of document.querySelectorAll("tbody tr"))r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase())}</script>')
print(json.dumps(dict(summary=summary,matched=matched),indent=2))
