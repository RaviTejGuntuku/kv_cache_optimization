"""Failure-first diagnostics from verified local artifacts; never reruns a cell."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from implementation.run_semantic_tasks import parse_json
from implementation.schema_validation import validator_for

SYSTEMS = ['ours', 'xgrammar_any_order', 'llguidance', 'unconstrained']
NAMES = ['SchemaMason', 'XGrammar', 'llguidance', 'Unconstrained']
METHOD_COLORS = ['#3155a4', '#b45d00', '#8d49a0', '#087e8b']
STATUSES = ['valid_completion', 'compiler_rejection', 'invalid_json', 'schema_invalid',
            'generation_deadline', 'context_exhaustion', 'runtime_failure']
LABELS = ['Conformant JSON', 'Compiler rejection', 'Malformed JSON', 'Schema violation',
          'Timeout', 'Context exhausted', 'Runtime error']
COLORS = ['#269468', '#87919e', '#d32f2f', '#f07836', '#d3aa13', '#8b5db3', '#422756']
STAGE_KEYS = ['before_artifact', 'initialization', 'generation']
STAGE_LABELS = ['Before artifact ready · wall', 'Request initialization · wall', 'Generation + assembly · wall']
DETAIL_KEYS = ['compile', 'mask_prepare', 'prefill_gpu', 'decode_gpu', 'mask_cpu', 'accept_cpu',
               'forced_proposal', 'forced_prefill', 'validation', 'semantic_scoring']
DETAIL_LABELS = ['Compile · CPU wall', 'Mask preparation · CPU wall', 'Prefill · GPU events',
                 'Decode · GPU events', 'Mask host · CPU wall', 'Accept host · CPU wall',
                 'Forced proposal · host wall', 'Forced prefill · wall', 'Validation · after response',
                 'Semantic scoring · after response']


def stats(values):
    values = [float(x) for x in values if x is not None and np.isfinite(x)]
    return dict(n=len(values), mean=float(np.mean(values)) if values else None,
                median=float(np.median(values)) if values else None,
                p95=float(np.percentile(values, 95)) if values else None)


def save(fig, out, stem):
    fig.savefig(out/f'{stem}.png', dpi=160, bbox_inches='tight')
    fig.savefig(out/f'{stem}.svg', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    out = args.run/'analysis'
    tasks = json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    task_ids = [t['id'] for t in tasks]
    task_map = {t['id']: t for t in tasks}
    cells, models, groups = [], [], []
    for control in sorted((args.run/'control').glob('*.json')):
        state = json.loads(control.read_text())
        raw = Path(state['local_results'])
        assert json.loads((raw/'local-verification.json').read_text())['passed']
        slug, model = control.stem, state['model']
        models.append(dict(slug=slug, name=model))
        details = out/'details'/slug
        details.mkdir(parents=True, exist_ok=True)
        for task in tasks:
            for system in SYSTEMS:
                path = raw/'full/evaluations'/f'{task["id"]}__{system}'/'result.json'
                row = json.loads(path.read_text())
                prep = json.loads((path.parent/'preparation.json').read_text())
                status = row['status']
                assert status in STATUSES, status
                schema_errors, parse_error = [], None
                if status in ['valid_completion', 'schema_invalid', 'invalid_json']:
                    try:
                        value = parse_json(row['output'])
                        schema_errors = [dict(keyword=e.validator, path=list(e.path),
                            schema_path=list(e.schema_path), message=e.message)
                            for e in validator_for(task['schema']).iter_errors(value)]
                    except (ValueError, TypeError) as error:
                        parse_error = str(error)
                    independent = 'invalid_json' if parse_error else 'schema_invalid' if schema_errors else 'valid_completion'
                    assert independent == status, (model, task['id'], system, status, independent)
                timing, components = row.get('timing', {}), row.get('components', {})
                warm = timing.get('warm_compilation_to_fulfillment_seconds')
                cold = timing.get('cold_generation_with_static_artifact_seconds')
                initial = timing.get('initialization_seconds')
                stages = dict(before_artifact=warm-cold if warm is not None and cold is not None else None,
                    initialization=initial, generation=timing.get('generation_seconds'))
                if warm is not None and all(x is not None for x in stages.values()):
                    assert abs(sum(stages.values())-warm) < 1e-6
                    assert min(stages.values()) >= 0
                detail = prep.get('detail', {})
                stages.update(compile=detail.get('compile_seconds'), mask_prepare=detail.get('mask_prepare_seconds'),
                    prefill_gpu=components.get('final_prefill_gpu_seconds'), decode_gpu=components.get('final_decode_gpu_seconds'),
                    mask_cpu=components.get('mask_host_seconds'), accept_cpu=components.get('accept_host_seconds'),
                    forced_proposal=timing.get('forced_proposal_host_seconds'), forced_prefill=timing.get('forced_prefill_wall_seconds'),
                    validation=timing.get('validation_seconds'), semantic_scoring=timing.get('semantic_scoring_seconds'))
                calls = row.get('calls', [])
                token_work = row.get('token_accounting', {})
                finite_stages = {k: stages[k] for k in STAGE_KEYS if stages[k] is not None}
                cell = dict(model=model, slug=slug, task=task['id'], system=system, status=status,
                    warm=warm, cold=cold, rejection_preparation_seconds=prep.get('preparation_seconds') if status=='compiler_rejection' else None,
                    stages=stages, dominant_phase=max(finite_stages, key=finite_stages.get) if finite_stages else 'rejection',
                    calls=len(calls), input_tokens=token_work.get('actual_model_input_tokens'),
                    selected_tokens=token_work.get('model_selected_output_tokens'),
                    forced_tokens=token_work.get('forced_prefill_tokens'), final_document_tokens=token_work.get('final_document_tokens'),
                    schema_keywords=sorted(set(e['keyword'] for e in schema_errors)),
                    error=parse_error or row.get('error'),
                    detail=f'details/{slug}/{task["id"]}__{system}.json', raw_path=str(path))
                cells.append(cell)
                call_details = [dict(call_id=c.get('call_id'), hole=c.get('hole'), phase=c.get('phase'),
                    finish_reason=c.get('finish_reason'), seconds=c.get('seconds'),
                    prefill_wall_seconds=c.get('prefill_wall_seconds'), decode_wall_seconds=c.get('decode_wall_seconds'),
                    time_to_first_token_seconds=c.get('time_to_first_token_seconds'),
                    logical_input_tokens=c.get('logical_input_tokens'), reused_prefix_tokens=c.get('prefix_reused_tokens'),
                    actual_model_input_tokens=c.get('actual_model_input_tokens'), output_tokens=len(c.get('output_ids', [])),
                    output_text=c.get('output_text', c.get('text', ''))) for c in calls]
                payload = dict(**cell, original_input=task.get('input'), original_schema=task['schema'],
                    output=row.get('output'), partial_output=row.get('partial_output'),
                    schema_errors=schema_errors, parse_error=parse_error, raw_error=row.get('error'),
                    generation=dict(result=row.get('generation', {}).get('result')), preparation=prep, timing=timing, components=components,
                    token_accounting=token_work, gpu_memory=row.get('gpu_memory'), calls_detail=call_details,
                    semantic_score=row.get('semantic_score'))
                (out/cell['detail']).write_text(json.dumps(payload, default=str))
        cohort = [c for c in cells if c['slug']==slug]
        common_valid = {t for t in task_ids if all(next(c for c in cohort if c['task']==t and c['system']==s)['status']=='valid_completion' for s in SYSTEMS)}
        for system in SYSTEMS:
            arm = [c for c in cohort if c['system']==system]
            valid = [c for c in arm if c['status']=='valid_completion']
            sets = dict(all_timed=[c for c in arm if c['warm'] is not None],
                        conformant=valid, common_conformant=[c for c in valid if c['task'] in common_valid])
            groups.append(dict(model=model, slug=slug, system=system,
                statuses=dict(Counter(c['status'] for c in arm)),
                latency={k: {window: stats(c[window] for c in v) for window in ['warm','cold']} for k,v in sets.items()},
                rejection_preparation=stats(c['rejection_preparation_seconds'] for c in arm),
                stages={k:stats(c['stages'][k] for c in valid) for k in STAGE_KEYS+DETAIL_KEYS},
                dominant_phase_counts=dict(Counter(c['dominant_phase'] for c in valid)),
                call_count=stats(c['calls'] for c in valid), input_tokens=stats(c['input_tokens'] for c in valid)))
        print(slug, 'loaded 240 cells and independently checked completed outputs', flush=True)

    assert len(cells)==960
    # Counts: every attempt belongs to one and only one outcome category.
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, model in zip(axes.flat, models):
        left = np.zeros(4)
        gs = [next(g for g in groups if g['slug']==model['slug'] and g['system']==s) for s in SYSTEMS]
        for status, label, color in zip(STATUSES, LABELS, COLORS):
            values = np.array([g['statuses'].get(status,0) for g in gs])
            ax.barh(range(4), values, left=left, color=color, label=label)
            for y,v,start in zip(range(4),values,left):
                if v: ax.text(start+v/2,y,str(v),ha='center',va='center',fontsize=9,color='white' if color not in ['#d3aa13','#f07836','#87919e'] else '#111')
            left += values
        assert np.all(left==60)
        ax.set_yticks(range(4),NAMES); ax.invert_yaxis();ax.set_xlim(0,60)
        ax.set_title(model['name'],fontsize=12);ax.set_xlabel('All 60 scheduled tasks · counts')
    fig.legend([Patch(color=c) for c in COLORS], LABELS, loc='lower center',ncol=4,fontsize=10)
    fig.suptitle('Schema outcomes · successes and failures\nRejection and noncompletion are not conformant documents',fontsize=17)
    fig.tight_layout(rect=(0,.1,1,.93));save(fig,out,'schema-outcomes')

    # Exact 60 × 4 task outcomes and paired task-level timing in separate windows.
    for model in models:
        lookup={(c['task'],c['system']):c for c in cells if c['slug']==model['slug']}
        matrix=np.array([[STATUSES.index(lookup[t,s]['status']) for s in SYSTEMS] for t in task_ids])
        fig,ax=plt.subplots(figsize=(10,21))
        ax.imshow(matrix,aspect='auto',cmap=ListedColormap(COLORS),vmin=-.5,vmax=6.5,interpolation='nearest')
        ax.set_xticks(range(4),NAMES);ax.xaxis.tick_top();ax.set_yticks(range(60),task_ids,fontsize=8)
        codes=['OK','REJ','JSON','SCHEMA','TIME','CTX','ERR']
        for i in range(60):
            for j in range(4):ax.text(j,i,codes[matrix[i,j]],ha='center',va='center',fontsize=8,color='white' if matrix[i,j] in [0,2,5,6] else '#111')
        fig.suptitle(model['name']+'\nEvery scheduled task · schema outcomes',fontsize=14,y=.995)
        fig.legend([Patch(color=c) for c in COLORS],LABELS,loc='lower center',ncol=3,fontsize=9)
        fig.tight_layout(rect=(0,.04,1,.97));save(fig,out,f'outcomes-{model["slug"]}')
        for window in ['warm','cold']:
            fig,ax=plt.subplots(figsize=(13,22))
            for j,system in enumerate(SYSTEMS):
                for i,task in enumerate(task_ids):
                    c=lookup[task,system]; value=c[window]
                    if value is None:continue
                    marker='o' if c['status']=='valid_completion' else '^' if c['status'] in ['invalid_json','schema_invalid'] else 'x'
                    ax.scatter(value,i+(j-1.5)*.18,s=22,color=METHOD_COLORS[j],marker=marker,linewidths=1)
            ax.set_yticks(range(60),task_ids,fontsize=8);ax.invert_yaxis();ax.set_xscale('log');ax.grid(axis='x',alpha=.25)
            ax.set_xlabel('Seconds · logarithmic axis · one measured attempt per point')
            boundary='Request entry before preparation → response or observed stop' if window=='warm' else 'Static artifact ready, fresh document KV → response or observed stop'
            ax.set_title(model['name']+'\n'+window.title()+' instrumented latency\n'+boundary,fontsize=13,pad=18)
            handles=[Line2D([0],[0],marker='o',color=c,linestyle='',label=n) for c,n in zip(METHOD_COLORS,NAMES)]
            handles += [Line2D([0],[0],marker=m,color='#333',linestyle='',label=n) for m,n in [('o','Conformant'),('^','Returned invalid document'),('x','Stopped without completion')]]
            fig.legend(handles=handles,loc='lower center',ncol=4,fontsize=9)
            fig.text(.5,.012,'Compiler rejections have no full-window observation and are omitted here; their preparation time is reported separately.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.05,1,1));save(fig,out,f'latency-{window}-{model["slug"]}')

    # Means and medians, with identical task subsets available as a separate panel.
    for window in ['warm','cold']:
        fig,axes=plt.subplots(4,3,figsize=(17,16))
        for i,model in enumerate(models):
            for j,(key,label) in enumerate([('all_timed','All timed attempts · includes failures'),('conformant','Conformant completions · method-specific'),('common_conformant','Conformant in all four methods · matched')]):
                ax=axes[i,j]
                for k,system in enumerate(SYSTEMS):
                    g=next(g for g in groups if g['slug']==model['slug'] and g['system']==system)['latency'][key][window]
                    ax.bar(k-.17,g['mean'] or 0,width=.32,color=METHOD_COLORS[k],alpha=.95)
                    ax.bar(k+.17,g['median'] or 0,width=.32,color=METHOD_COLORS[k],alpha=.4,hatch='//')
                    ax.text(k,0,f'n={g["n"]}',ha='center',va='bottom',fontsize=8)
                ax.set_xticks(range(4),NAMES,rotation=18,fontsize=8);ax.set_ylabel('Seconds');ax.grid(axis='y',alpha=.2)
                ax.set_title(model['name'].split('/')[-1]+'\n'+label,fontsize=10)
        fig.suptitle(window.title()+' latency · mean (solid) and median (hatched)\nOne attempt per task/model/method; statistics across tasks, not repeated trials',fontsize=16)
        boundary = ('Request entry before compilation/preparation → response or observed stop' if window=='warm'
                    else 'Static artifact ready and fresh document KV → response or observed stop')
        fig.text(.5,.012,boundary+'\nAll-timed excludes compiler rejections; failures show elapsed-to-stop, not successful latency.',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.035,1,.95));save(fig,out,f'latency-summary-{window}')
        for model in models:
            fig,axes=plt.subplots(1,3,figsize=(16,5.5))
            for ax,(key,label) in zip(axes,[('all_timed','All timed attempts · includes failures'),('conformant','Conformant · method-specific tasks'),('common_conformant','Conformant in all four · matched tasks')]):
                for k,system in enumerate(SYSTEMS):
                    g=next(g for g in groups if g['slug']==model['slug'] and g['system']==system)['latency'][key][window]
                    ax.bar(k-.17,g['mean'] or 0,width=.32,color=METHOD_COLORS[k])
                    ax.bar(k+.17,g['median'] or 0,width=.32,color=METHOD_COLORS[k],alpha=.4,hatch='//')
                    ax.text(k,0,f'n={g["n"]}',ha='center',va='bottom',fontsize=9)
                ax.set_xticks(range(4),NAMES,rotation=18,fontsize=9);ax.set_ylabel('Seconds');ax.grid(axis='y',alpha=.2);ax.set_title(label,fontsize=11)
            fig.suptitle(model['name']+' · '+window+' latency\nMean (solid) and median (hatched) across tasks; one attempt per cell',fontsize=15)
            fig.text(.5,.012,boundary+'\nCompiler rejections excluded from full-window timing; reported separately as preparation-only elapsed time.',ha='center',fontsize=10)
            fig.tight_layout(rect=(0,.09,1,.87));save(fig,out,f'latency-summary-{window}-{model["slug"]}')

    # Nonoverlapping wall phases; GPU/CPU component measurements are separate.
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    phase_colors=['#476da8','#9fa9b7','#39a487']
    for ax,model in zip(axes.flat,models):
        left=np.zeros(4)
        for key,label,color in zip(STAGE_KEYS,STAGE_LABELS,phase_colors):
            values=[next(g for g in groups if g['slug']==model['slug'] and g['system']==s)['stages'][key]['mean'] or 0 for s in SYSTEMS]
            ax.barh(range(4),values,left=left,label=label,color=color);left+=values
        ax.set_yticks(range(4),NAMES);ax.invert_yaxis();ax.set_xlabel('Mean seconds · conformant completions only')
        ax.set_title(model['name'],fontsize=12)
    fig.suptitle('Where wall time goes\nDisjoint phases sum to the directly recorded warm window',fontsize=17)
    fig.legend([Patch(color=c) for c in phase_colors],STAGE_LABELS,loc='lower center',ncol=3)
    fig.tight_layout(rect=(0,.06,1,.93));save(fig,out,'bottleneck-wall')
    fig,axes=plt.subplots(2,2,figsize=(17,12))
    component_max = max(g['stages'][k]['mean'] or 0 for g in groups for k in DETAIL_KEYS)
    for ax,model in zip(axes.flat,models):
        values=np.array([[next(g for g in groups if g['slug']==model['slug'] and g['system']==s)['stages'][k]['mean'] if next(g for g in groups if g['slug']==model['slug'] and g['system']==s)['stages'][k]['n'] else np.nan for s in SYSTEMS] for k in DETAIL_KEYS])
        ax.imshow(np.log1p(values),aspect='auto',cmap='YlGnBu',vmin=0,vmax=np.log1p(component_max))
        for i in range(len(DETAIL_KEYS)):
            for j in range(4):ax.text(j,i,'N/A' if np.isnan(values[i,j]) else f'{values[i,j]:.3f}',ha='center',va='center',fontsize=9,color='white' if values[i,j]>4 else '#111')
        ax.set_yticks(range(len(DETAIL_KEYS)),DETAIL_LABELS,fontsize=9);ax.set_xticks(range(4),NAMES,rotation=20,fontsize=9);ax.set_title(model['name'],fontsize=11)
    fig.suptitle('Measured components · mean seconds on conformant completions\nCPU wall and GPU event measurements overlap: do not add these rows',fontsize=16)
    fig.text(.5,.01,'Shared color scale across models. N/A = not separately recorded or not applicable; it does not mean zero.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.03,1,.94));save(fig,out,'bottleneck-components')

    payload=dict(models=models,systems=SYSTEMS,names=NAMES,method_colors=METHOD_COLORS,
        statuses=STATUSES,status_labels=LABELS,status_colors=COLORS,tasks=task_ids,cells=cells,groups=groups,
        stage_keys=STAGE_KEYS,stage_labels=STAGE_LABELS,component_keys=DETAIL_KEYS,component_labels=DETAIL_LABELS,
        protocol='One attempt per cell; BF16, strict deterministic greedy, seed 0, reasoning disabled. No new GPU runs or output repairs.',
        timing_note='Warm: request entry before preparation through response/observed stop. Cold: artifact ready with fresh document KV through response/observed stop. Compiler rejection only has preparation timing. Instrumented, not uninstrumented production latency.')
    (out/'diagnostics.json').write_text(json.dumps(payload,default=str))
    flat=[{k:c[k] for k in ['model','task','system','status','warm','cold','rejection_preparation_seconds','dominant_phase','calls','input_tokens','selected_tokens','raw_path']}|{f'stage_{k}':v for k,v in c['stages'].items()} for c in cells]
    with (out/'diagnostic-cells.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=flat[0]);writer.writeheader();writer.writerows(flat)
    failures=[c for c in cells if c['status']!='valid_completion']
    (out/'failure-index.json').write_text(json.dumps(failures,indent=2))
    print('Wrote diagnostics:',len(cells),'cells;',len(failures),'nonconformant/rejected/noncompleted outcomes',flush=True)


if __name__=='__main__':
    main()
