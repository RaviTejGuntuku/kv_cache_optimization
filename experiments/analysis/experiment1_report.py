"""Report immutable, locally synced Experiment 1 task evaluations; never impute pending outcomes."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

METHODS = ('unconstrained', 'xgrammar', 'llguidance', 'ours-mask0', 'ours-mask1', 'ours-mask2')
PRIMARY = ('unconstrained', 'xgrammar', 'llguidance', 'ours-mask2')


# Mutually exclusive display categories; raw terminal statuses remain unchanged.
OUTCOMES = {
    'valid_completion': ('Valid JSON + schema', '#27866b'),
    'compiler_rejection': ('Compiler rejection', '#8b74b4'),
    'invalid_json': ('Invalid JSON', '#d45252'),
    'schema_violation': ('Schema violation', '#ef9661'),
    'invalid_hole_answer': ('Invalid hole answer', '#b15d83'),
    'hole_allowance_exhausted': ('Hole token allowance exhausted', '#d8ad45'),
    'reasoning_deadline': ('Deadline: reasoning phase', '#4b82bc'),
    'final_deadline': ('Deadline: final-answer phase', '#80afd0'),
    'generation_deadline': ('Deadline: phase unknown', '#78949b'),
    'runtime_failure': ('Other runtime failure', '#76564c'),
    'context_exhaustion': ('Context window exhausted', '#a18362'),
    'invalid_output': ('Invalid output: unclassified', '#a75d5d'),
    'other': ('Other terminal outcome', '#747474'),
    'pending': ('Pending (not a failure)', '#e0e4e8'),
}


def classify_outcome(raw):
    """Classify evidence, never infer repetition/nontermination from a deadline."""
    status=raw['status']
    if status=='invalid_output':
        errors=raw.get('validation_errors') or []
        if any(isinstance(e,dict) and e.get('keyword') for e in errors):
            return 'schema_violation'
        # Runner emits JSON decoder errors as strings, schema validator errors as dicts.
        if errors and all(isinstance(e,str) for e in errors):
            return 'invalid_json'
        return 'invalid_output'
    if status=='runtime_failure':
        result=raw.get('generation',{}).get('result',{})
        if result.get('code')=='MODEL_OUTPUT_INVALID':
            return 'invalid_hole_answer'
        return 'runtime_failure'
    if status=='answer_exhaustion':return 'hole_allowance_exhausted'
    if status=='generation_deadline':
        phase=raw.get('calls',[])[-1].get('phase') if raw.get('calls') else None
        return {'reasoning':'reasoning_deadline','final':'final_deadline'}.get(phase,'generation_deadline')
    return status if status in OUTCOMES else 'other'


def outcome_counts(rows, methods, reasoning, task_count):
    result=[]
    for name in methods:
        selected=[r for r in rows if r['method']==name and r['reasoning']==reasoning]
        counts=Counter(r['outcome'] for r in selected)
        counts['pending']=task_count-len(selected)
        result.append(dict(method=name,reasoning=reasoning,counts=dict(counts)))
    return result


def method(attempt):
    return f"ours-mask{attempt['mask_mode']}" if attempt['system'] == 'ours' else attempt['system']


def aggregate(rows, methods, expected_per_method):
    result = []
    for name in methods:
        selected = [r for r in rows if r['method'] == name]
        valid = [r for r in selected if r['valid']]
        result.append(dict(method=name, observed=len(selected), expected=expected_per_method,
                           pending=expected_per_method-len(selected), valid=len(valid),
                           valid_rate_observed=len(valid)/len(selected) if selected else None,
                           statuses=dict(Counter(r['status'] for r in selected)),
                           valid_e2e_median=statistics.median(r['end_to_end_seconds'] for r in valid) if valid else None))
    return result


def paired_ratios(rows):
    indexed = {(r['id'], r['method'], r['reasoning'], r['seed']): r for r in rows}
    pairs = []
    for r in rows:
        if r['method'] != 'ours-mask2' or not r['valid']:
            continue
        for baseline in PRIMARY[:-1]:
            other = indexed.get((r['id'], baseline, r['reasoning'], r['seed']))
            if other and other['valid'] and other['end_to_end_seconds'] > 0:
                pairs.append(dict(id=r['id'], baseline=baseline, reasoning=r['reasoning'],
                                  ratio=r['end_to_end_seconds']/other['end_to_end_seconds']))
    return pairs


def completion_curve(rows, horizon):
    """Observed-denominator completion CDF, retaining failures and zero-success groups."""
    times=sorted(r['end_to_end_seconds'] for r in rows if r['valid'])
    fractions=[(i+1)/len(rows) for i in range(len(times))]
    return [0]+times+[horizon], [0]+fractions+[fractions[-1] if fractions else 0]


def make_figures(summary, outputdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = []
    rows = summary['rows']
    def save(fig, name, caption):
        fig.tight_layout(rect=(0,.18,1,1) if name=='all-outcomes' else (0,0,1,1))
        for ext in ('png', 'svg'):
            fig.savefig(outputdir / f'{name}.{ext}', dpi=170, bbox_inches='tight')
        plt.close(fig)
        figures.append(dict(name=name, caption=caption))
    settings=summary['reasoning_settings']
    present=[k for k in OUTCOMES if any(g['counts'].get(k,0) for g in summary['outcome_groups'])]
    fig,axes=plt.subplots(1,len(settings),figsize=(8*len(settings),5.3),squeeze=False)
    for ax,reasoning in zip(axes[0],settings):
        groups=[g for g in summary['outcome_groups'] if g['reasoning']==reasoning]
        left=[0]*len(groups)
        for category in present:
            label,color=OUTCOMES[category];values=[g['counts'].get(category,0) for g in groups]
            ax.barh(range(len(groups)),values,left=left,color=color,label=label,edgecolor='white',linewidth=.5)
            for i,value in enumerate(values):
                if value:
                    ax.text(left[i]+value/2,i,str(value),ha='center',va='center',fontsize=10,fontweight='bold',color='black' if category in ('pending','hole_allowance_exhausted','final_deadline','schema_violation') else 'white')
            left=[a+b for a,b in zip(left,values)]
        ax.set_yticks(range(len(groups)),[g['method'] for g in groups])
        ax.invert_yaxis();ax.set_xlim(0,len(summary['tasks']));ax.set_xticks(range(len(summary['tasks'])+1))
        ax.set(xlabel='Number of tasks',title=f'Reasoning {"on" if reasoning else "off"} — {len(summary["tasks"])} tasks per setting')
    handles,labels=axes[0][0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8,bbox_to_anchor=(.5,.01))
    fig.subplots_adjust(bottom=.25)
    save(fig,'all-outcomes','Every setting has the same task denominator. Internal counts are mutually exclusive outcomes; pending evaluations are not failures. Deadline phases come from the last recorded model call, not a claim of nontermination.')
    categories=[k for k in OUTCOMES if k!='valid_completion' and (k in present or k=='pending')]
    fig,axes=plt.subplots(1,len(settings),figsize=(8*len(settings),max(4,len(categories)*.48+1.6)),squeeze=False)
    for ax,reasoning in zip(axes[0],settings):
        groups=[g for g in summary['outcome_groups'] if g['reasoning']==reasoning]
        matrix=[[g['counts'].get(k,0) for g in groups] for k in categories]
        ax.imshow(matrix,cmap='YlOrRd',vmin=0,vmax=len(summary['tasks']),aspect='auto')
        for y,values in enumerate(matrix):
            for x,v in enumerate(values):ax.text(x,y,str(v),ha='center',va='center',color='white' if v>len(summary['tasks'])/2 else 'black',fontsize=10)
        ax.set_xticks(range(len(groups)),[g['method'] for g in groups],rotation=35,ha='right')
        ax.set_yticks(range(len(categories)),[OUTCOMES[k][0] for k in categories])
        ax.set_title(f'Reasoning {"on" if reasoning else "off"} — failure / pending counts')
    save(fig,'error-taxonomy','Counts by recorded failure category and setting. Zero cells are explicit. Pending is shown separately and is not an error. Invalid hole answers are model-output contract violations, not necessarily engine crashes.')
    complete_label = 'complete, matched tasks' if summary['complete'] else 'partial, task mixes may differ'
    caption = ('Denominator: all observed evaluations, including failures. '
               'All methods use the same tasks.' if summary['complete'] else
               'Partial snapshot: denominators are observed evaluations, including failures; task mixes may differ.')
    max_time = max([r['end_to_end_seconds'] for r in rows] + [1])
    def curves(ax, methods, reasoning):
        for name in methods:
            selected = [r for r in rows if r['method']==name and r['reasoning']==reasoning]
            if not selected:
                continue
            x, y = completion_curve(selected, max_time)
            ax.step(x, y, where='post', label=f'{name} (n={len(selected)})')
        ax.set(xlabel='End-to-end seconds (model load excluded)',
               ylabel='Valid completion / observed evaluations', ylim=(-.025,1.05), xlim=(0,max_time))
        ax.legend(fontsize=8)
    fig, ax = plt.subplots(figsize=(9,4))
    curves(ax, PRIMARY, False)
    ax.set_title(f'Primary comparison, reasoning off ({complete_label})')
    save(fig, 'latency-validity', caption + ' Zero-success methods remain visible at zero; curves extend to the same observed time horizon.')
    settings = summary['reasoning_settings']
    fig, axes = plt.subplots(1,len(settings),figsize=(8*len(settings),4),squeeze=False)
    for ax, reasoning in zip(axes[0],settings):
        curves(ax, summary['methods'], reasoning)
        ax.set_title(f'Reasoning {"on" if reasoning else "off"} ({complete_label})')
    save(fig,'latency-validity-ablations',caption + ' Reasoning settings are shown separately; no zero-success configuration is omitted.')
    fig, ax = plt.subplots(figsize=(9, 4))
    pairs = summary['paired_valid_latency_ratios']
    labels=[]
    for baseline in PRIMARY[:-1]:
        for reasoning in (False, True):
            values=[p['ratio'] for p in pairs if p['baseline']==baseline and p['reasoning']==reasoning]
            if values:
                x=len(labels);labels.append(f'{baseline}\nreasoning {int(reasoning)}\nn={len(values)}')
                ax.scatter([x]*len(values), values, alpha=.65)
                ax.plot([x-.15,x+.15],[statistics.median(values)]*2,color='black')
    ax.axhline(1,color='gray',linestyle='--');ax.set_xticks(range(len(labels)),labels)
    ax.set(ylabel='Ours-mask2 / baseline end-to-end time', title='Paired valid evaluations only; below 1 means ours is faster')
    save(fig,'paired-latency','Each dot is one same-task, same-seed, same-reasoning successful pair. Black line is the median; no confidence intervals are claimed.')
    fig, ax=plt.subplots(figsize=(10,4)); labels=[]; setup=[]; generation=[]
    for name in summary['methods']:
        for reasoning in (False,True):
            selected=[r for r in rows if r['method']==name and r['reasoning']==reasoning]
            if selected:
                labels.append(f'{name}\nr{int(reasoning)} n={len(selected)}')
                setup.append(statistics.mean(r['setup_seconds'] for r in selected))
                generation.append(statistics.mean(r['generation_seconds'] for r in selected))
    ax.bar(labels,setup,label='setup');ax.bar(labels,generation,bottom=setup,label='generation')
    ax.set(ylabel='Mean seconds',title='Observed evaluations, including failures; ' + ('matched tasks' if summary['complete'] else 'partial task mixes'));ax.tick_params(axis='x',rotation=35);ax.legend()
    save(fig,'setup-generation','Setup and generation are measured wall-clock spans; GPU and host submetrics overlap and are not added. Model load is excluded.')
    fig, axes=plt.subplots(1,2,figsize=(11,4))
    labels=[]; reasoning_counts=[]; answer_counts=[]; masses=[]
    for name in summary['methods']:
        for reasoning in (False,True):
            selected=[r for r in rows if r['method']==name and r['reasoning']==reasoning]
            if selected:
                labels.append(f'{name} r{int(reasoning)}')
                reasoning_counts.append(statistics.mean(r.get('reasoning_tokens') or 0 for r in selected))
                answer_counts.append(statistics.mean(r.get('answer_tokens') or 0 for r in selected))
                measured=[r['mask_metrics'] for r in selected if r.get('mask_metrics') and r['mask_metrics'].get('steps',0)>0]
                masses.append(sum(m['removed_mass_sum'] for m in measured)/sum(m['steps'] for m in measured) if measured else None)
    axes[0].bar(labels,reasoning_counts,label='reasoning')
    axes[0].bar(labels,answer_counts,bottom=reasoning_counts,label='answer')
    axes[0].set(ylabel='Mean generated tokens / observed evaluation',title='Token cost');axes[0].legend()
    measured_indices=[i for i,m in enumerate(masses) if m is not None]
    axes[1].bar(measured_indices,[masses[i] for i in measured_indices])
    axes[1].set_xticks(range(len(labels)),labels)
    axes[1].set(ylabel='Removed probability mass / measured step',title='Mask effect (step-weighted, available metrics only)')
    for ax in axes: ax.tick_params(axis='x',rotation=75,labelsize=7)
    save(fig,'tokens-mask','Removed mass is the naive per-step approximation, not a joint sequence probability. Missing mass measurements have no bar; mean token counts include failed evaluations.')
    return figures


def generate_report(inputdir, outputdir, *, expected=144, cohort='original', graphs=True):
    inputdir, outputdir = Path(inputdir), Path(outputdir)
    manifest=json.loads((inputdir/'manifest.json').read_text())
    if expected not in (144,72): raise ValueError('expected must be 144 or 72')
    methods=list(METHODS)
    reasoning_settings=[False,True] if expected==144 else [False]
    tasks=sorted(manifest['caps'])
    if len(tasks)*len(methods)*len(reasoning_settings) != expected:
        raise ValueError('Manifest task count does not match explicit study size')
    outputdir.mkdir(parents=True,exist_ok=True); (outputdir/'details').mkdir(exist_ok=True)
    rows=[];seen=set()
    for path in sorted((inputdir/'attempts').glob('*.json')):
        a=json.loads(path.read_text()); name=method(a)
        identity=(a['id'],name,bool(a['reasoning']),a['seed'])
        if identity in seen: raise ValueError(f'Duplicate evaluation: {identity}')
        if a['id'] not in tasks or name not in methods or a['seed'] != manifest['seed'] or a['reasoning'] not in reasoning_settings:
            raise ValueError(f'Unexpected evaluation for cohort: {identity}')
        seen.add(identity)
        key=hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
        valid=a['status']=='valid_completion' and a.get('schema_valid') is True
        row={k:a.get(k) for k in ('id','status','seed','reasoning','schema_valid','semantic_score','setup_seconds','generation_seconds','end_to_end_seconds','reasoning_tokens','answer_tokens','generated_tokens','reasoning_seconds','answer_seconds','components','work','generation_cap_seconds')}
        row.update(method=name,valid=valid,outcome=classify_outcome(a),outcome_label=OUTCOMES[classify_outcome(a)][0],key=key,detail=f'details/{key}.json',mask_metrics=a.get('generation',{}).get('mask_metrics'))
        rows.append(row)
        calls=[]
        for call in a.get('calls',[]):
            c={k:v for k,v in call.items() if k not in ('input_ids','output_ids','conversation_messages')}
            c.update(input_token_count=len(call.get('input_ids',[])),output_token_count=len(call.get('output_ids',[])))
            calls.append(c)
        detail={k:a.get(k) for k in ('schema','original_input','output','validation_errors','compilation','warnings','prompt','setup_detail','error')}
        detail.update(row,calls=calls,runtime_result=a.get('generation',{}).get('result'),raw_source=str(path),compiler_cohort=cohort)
        (outputdir/'details'/f'{key}.json').write_text(json.dumps(detail,ensure_ascii=False))
    primary_methods=[m for m in PRIMARY if m in methods]
    primary_rows=[r for r in rows if not r['reasoning'] and r['method'] in primary_methods]
    summary=dict(cohort=cohort,expected=expected,observed=len(rows),pending=expected-len(rows),complete=len(rows)==expected,
                 manifest=manifest,tasks=tasks,methods=methods,reasoning_settings=reasoning_settings,rows=rows,
                 primary=dict(expected=len(tasks)*len(primary_methods),observed=len(primary_rows),groups=aggregate(primary_rows,primary_methods,len(tasks))),
                 groups=aggregate(rows,methods,len(tasks)*len(reasoning_settings)),paired_valid_latency_ratios=paired_ratios(rows),
                 limitations=['One seed; no statistical confidence intervals.', 'Semantic scores are only the saved task rubrics; unscored tasks are not semantic successes.', 'Partial comparisons can have different task mixes; use paired valid latency separately.', 'Compiler cohorts are kept separate. Missing evaluations are pending, not failures.'])
    summary['outcome_groups']=[g for reasoning in reasoning_settings for g in outcome_counts(rows,methods,reasoning,len(tasks))]
    summary['outcome_taxonomy']={k:v[0] for k,v in OUTCOMES.items()}
    summary['figures']=make_figures(summary,outputdir) if graphs else []
    (outputdir/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputdir',type=Path);p.add_argument('outputdir',type=Path)
    p.add_argument('--expected',type=int,choices=(144,72),default=144)
    p.add_argument('--cohort',default='original');p.add_argument('--no-graphs',action='store_true')
    args=p.parse_args();report=generate_report(args.inputdir,args.outputdir,expected=args.expected,cohort=args.cohort,graphs=not args.no_graphs)
    print(f"{report['cohort']}: {report['observed']}/{report['expected']} observed; {report['pending']} pending")
