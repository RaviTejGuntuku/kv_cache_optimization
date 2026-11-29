"""Reproducible local figures from normalized, sealed-study analysis records."""
import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarking.grammar_headroom.study_catalog import load_catalog
from benchmarking.grammar_headroom.rescore_fences import strip_fences

BENCHMARKS = ['JSONSchemaBench', 'SchemaBench', 'BFCL']
FOLLOWUP = '20261102T172210Z__schema_json_followup'
NAMES = {
    'Qwen/Qwen3-8B': 'Qwen3-8B',
    'Qwen/Qwen3-14B': 'Qwen3-14B',
    'mistralai/Mistral-7B-Instruct-v0.3': 'Mistral-7B',
    'mistralai/Mistral-Small-24B-Instruct-2501': 'Mistral-24B',
    'gpt-5.4-mini-2026-03-17': 'GPT-5.4 mini',
    'claude-haiku-5-5': 'Claude Haiku 5.5',
}
COLORS = ['#0072B2', '#E69F00', '#009E73']
KINDS = ['Correct', 'JSON syntax error', 'Schema error', 'BFCL answer error']
ERROR_COLORS = ['#009E73', '#CC79A7', '#E69F00', '#0072B2']


def eligible(row):
    c = row['condition']
    return (not row.get('legacy') and row['phase'] != 'pilot'
            and row.get('selected_latest', True) and not row.get('reused_from')
            and c['output_mode'] == 'structured')


def taxonomy(row):
    if row['completion'] != 'complete':
        return 'Incomplete'
    if row['json_syntax_ok'] is False:
        return 'JSON syntax error'
    if row['schema_ok'] is False:
        return 'Schema error'
    if row['benchmark'] == 'BFCL' and row['bfcl_task_ok'] is False:
        return 'BFCL answer error'
    assert row['success'] is True, row['attempt_id']
    return 'Correct'


def full_context(rows):
    """Latest run per model/task, independent of outcome; no duplicate tasks."""
    selected = {}
    for row in sorted(rows, key=lambda r: r['finished_at']):
        c = row['condition']
        if c['retention'] == 1 and c['constraint_engine'] == 'none':
            selected[c['model']['id'], c['task_id']] = row
    return list(selected.values())


def pair_stats(rows):
    rows = [r for r in rows if r['study_id'] == FOLLOWUP]
    key = lambda r: (r['condition']['model']['id'], r['condition']['task_id'],
                     r['condition']['constraint_engine'])
    controls = {key(r): r for r in rows if r['condition']['policy'] == 'full_kv'}
    groups = {}
    for row in rows:
        c = row['condition']
        if c['policy'] == 'full_kv' or key(row) not in controls:
            continue
        group = (c['model']['id'], row['benchmark'], c['constraint_engine'], c['policy'], c['retention'])
        groups.setdefault(group, []).append((controls[key(row)], row))
    result = []
    for (model, benchmark, decoder, policy, retention), pairs in sorted(groups.items()):
        complete = [(b, r) for b, r in pairs if b['completion'] == r['completion'] == 'complete']
        result.append(dict(model=model, benchmark=benchmark, decoder=decoder, policy=policy,
                           retention=retention, matched=len(pairs), both_complete=len(complete),
                           full_pass=sum(b['success'] for b, r in complete),
                           evicted_pass=sum(r['success'] for b, r in complete),
                           lost=sum(b['success'] and not r['success'] for b, r in complete),
                           gained=sum(not b['success'] and r['success'] for b, r in complete),
                           pairs=[dict(full=b['attempt_id'], evicted=r['attempt_id'],
                                       task=r['condition']['task_id']) for b, r in pairs]))
    return result


def save(fig, out, name):
    for ext in ['png', 'pdf']:
        fig.savefig(out / (name + '.' + ext), dpi=190, facecolor='white')
    plt.close(fig)


def full_plot(base, models, out, title, filename):
    fig, ax = plt.subplots(figsize=(max(10, 3 * len(models)), 6.3))
    x = np.arange(len(models))
    for j, bench in enumerate(['Overall'] + BENCHMARKS):
        subset = [[r for r in base if r['condition']['model']['id'] == m and (bench == 'Overall' or r['benchmark'] == bench)
                   and r['completion'] == 'complete'] for m in models]
        values = [sum(r['success'] for r in xs) / len(xs) * 100 if xs else 0 for xs in subset]
        bars = ax.bar(x + (j-1.5)*.21, values, .19, label=bench, color=(['#555555'] + COLORS)[j])
        for bar, xs in zip(bars, subset):
            n = sum(r['success'] for r in xs)
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5, f'{n}/{len(xs)}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set(xticks=x, xticklabels=[NAMES[m] for m in models], ylim=(0, 115),
           ylabel='Fully correct / completed tasks (%)', title=title)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.11), ncol=4, frameon=False)
    ax.set_yticks(range(0, 101, 20)); ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
    fig.text(.03, .025, 'Labels: correct/completed. No XGrammar; enclosing Markdown fences removed.\n'
             'BFCL: schema AND answer correct. Other benchmarks: schema correct. Coverage differs across open models.',
             fontsize=10)
    fig.subplots_adjust(bottom=.24, top=.9, left=.09, right=.98)
    save(fig, out, filename)


def error_plot(base, models, out):
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)
    stats = []
    for ax, bench in zip(axes, BENCHMARKS):
        for i, model in enumerate(models):
            xs = [r for r in base if r['condition']['model']['id'] == model and r['benchmark'] == bench
                  and r['completion'] == 'complete']
            counts = Counter(taxonomy(r) for r in xs)
            stats.append(dict(model=model, benchmark=bench, completed=len(xs), **counts))
            left = 0
            for kind, color in zip(KINDS, ERROR_COLORS):
                n = counts[kind]; width = 100*n/len(xs) if xs else 0
                ax.barh(i, width, left=left, color=color, height=.65)
                if n:
                    ax.text(left+width/2, i, str(n), ha='center', va='center', fontsize=9,
                            color='white' if kind in ['Correct', 'BFCL answer error'] else 'black')
                left += width
        ax.set(title=bench, xlim=(0, 100), xlabel='% of completed tasks')
        ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
    axes[0].invert_yaxis()
    fig.suptitle('Full-context error taxonomy · no constrained decoding', fontsize=18)
    fig.legend([plt.Rectangle((0,0),1,1,color=c) for c in ERROR_COLORS], KINDS,
               loc='lower center', bbox_to_anchor=(.5,.08), ncol=4, frameon=False)
    fig.text(.03,.025,'Counts printed inside segments. Mutually exclusive: syntax → schema → BFCL answer.\n'
             '“BFCL answer error” means valid schema, wrong calls/arguments; schema failures may also have BFCL errors.',
             fontsize=10)
    fig.subplots_adjust(left=.12, right=.98, bottom=.22, top=.86, wspace=.12)
    save(fig,out,'error_taxonomy')
    return stats


def eviction_summary(stats, decoder):
    """Pool matched model-task pairs, preserving their completion denominators."""
    summary = []
    for title, benchmarks in [('Schema conformance', BENCHMARKS[:2]), ('BFCL correctness', ['BFCL'])]:
        for policy in ['fifo', 'h2o']:
            for retention in [.75, .5, .25]:
                selected = [s for s in stats if s['decoder'] == decoder
                            and s['benchmark'] in benchmarks and s['policy'] == policy
                            and s['retention'] == retention]
                counts = {k: sum(s[k] for s in selected) for k in
                          ['matched', 'both_complete', 'full_pass', 'evicted_pass', 'lost', 'gained']}
                summary.append(dict(metric=title, policy=policy, retention=retention, **counts))
    return summary


def eviction_plot(stats, decoder, out):
    summary = eviction_summary(stats, decoder)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), sharey=True)
    order = [(p, r) for p in ['fifo', 'h2o'] for r in [.75, .5, .25]]
    for ax, metric in zip(axes, ['Schema conformance', 'BFCL correctness']):
        selected = [s for s in summary if s['metric'] == metric]
        for i, s in enumerate(selected):
            n = s['both_complete']
            if n:
                a, b = 100*s['full_pass']/n, 100*s['evicted_pass']/n
                ax.plot([a, b], [i, i], color='#aaaaaa', lw=2.5)
                ax.scatter(a, i, color='#0072B2', marker='o', s=80, zorder=3)
                ax.scatter(b, i, color='#D55E00', marker='X', s=90, zorder=4)
                ax.text(107, i, f"{s['full_pass']} → {s['evicted_pass']} / {n}",
                        va='center', fontsize=11)
            else:
                ax.text(5, i, 'No completed pairs', va='center')
            ax.text(154, i, f"{n}/{s['matched']}", va='center', fontsize=10, color='#555555')
        ax.text(107, -.65, 'Correct pairs\nFull → evicted / total', fontsize=9, fontweight='bold')
        ax.text(154, -.65, 'Completed /\nmatched', fontsize=9)
        title = 'Schema conformance\nSchemaBench + JSONSchemaBench' if metric == 'Schema conformance' else 'BFCL correctness\nSchema-valid AND correct function calls'
        ax.set(title=title, xlim=(-3, 180), ylim=(5.6, -1), xticks=[0, 25, 50, 75, 100],
               xlabel='Accuracy among completed pairs (%)')
        ax.set_yticks(range(6), [f"{p.upper()} · {int(r*100)}% kept" for p, r in order])
        ax.axhline(2.5, color='#dddddd', lw=1)
        ax.grid(axis='x', alpha=.15)
    fig.suptitle('Eviction effects · '+('no XGrammar' if decoder == 'none' else 'XGrammar enabled'), fontsize=19)
    fig.legend([plt.Line2D([], [], marker='o', color='#0072B2', ls=''),
                plt.Line2D([], [], marker='X', color='#D55E00', ls='')],
               ['Full context', 'Evicted KV'], loc='lower center', bbox_to_anchor=(.5, .13),
               ncol=2, frameon=False)
    fig.text(.03, .035,
             'Pooled across Qwen3-8B, Qwen3-14B and Mistral-7B; matched model/task/decoder pairs only. Markdown fences removed.\n'
             'Schema benchmarks are pooled by task count. Incomplete pairs excluded; small, differing pair sets limit comparisons between rows.',
             fontsize=10)
    fig.subplots_adjust(left=.15, right=.98, bottom=.28, top=.82, wspace=.14)
    save(fig, out, 'eviction_'+decoder)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path('experiments/results'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    rows=[r for r in load_catalog(args.results)['rows'] if eligible(r)]
    base=full_context(rows)
    opens=list(NAMES)[:4];closed=list(NAMES)[4:]
    full_plot(base,opens,out,'Full-context correctness · open models','full_context_open')
    full_plot(base,closed,out,'Full-context correctness · closed models','full_context_closed')
    errors=error_plot(base,opens+closed,out)
    pairs=pair_stats(rows)
    for decoder in ['none','xgrammar']:eviction_plot(pairs,decoder,out)
    provenance=[dict(study=r['study_id'],attempt=r['attempt_id'],model=r['condition']['model']['id'],
                     task=r['condition']['task_id'],benchmark=r['benchmark'],completion=r['completion'],
                     correct=r['success']) for r in base]
    (out/'statistics.json').write_text(json.dumps(dict(full_context=errors,eviction=pairs,provenance=provenance),indent=2)+'\n')
    # Curated cases span syntax, schema, answer semantics, and paired eviction losses.
    choices=[
        ('Unescaped control character','Qwen/Qwen3-14B','sb-escape-553','full_kv',1,None),
        ('Schema-valid but wrong argument','Qwen/Qwen3-14B','bfcl-simple_python_267','full_kv',1,None),
        ('UUID pattern violation','mistralai/Mistral-Small-24B-Instruct-2501','jsb-Github_hard-o21352','full_kv',1,None),
        ('oneOf branches both match','gpt-5.4-mini-2026-03-17','jsb-Glaiveai2K-calculate_volume_82c6c066','provider_managed',1,None),
        ('Exact string preservation','claude-haiku-5-5','sb-escape-582','provider_managed',1,None),
        ('Eviction replaces requested case name','Qwen/Qwen3-14B','bfcl-simple_python_172','h2o',.25,FOLLOWUP),
        ('Eviction changes contribution amount','Qwen/Qwen3-8B','bfcl-parallel_182','h2o',.75,FOLLOWUP),
    ]
    cases=[]
    for title,model,task,policy,retention,study in choices:
        candidates=[r for r in (rows if study else base) if r['condition']['model']['id']==model
                    and r['condition']['task_id']==task and r['condition']['policy']==policy
                    and r['condition']['retention']==retention and r['condition']['constraint_engine']=='none'
                    and (not study or r['study_id']==study)]
        row=max(candidates,key=lambda r:r['finished_at'])
        case=dict(title=title,record=row)
        if study:
            case['full_control']=next(r for r in rows if r['study_id']==study and r['condition']['model']['id']==model
                                     and r['condition']['task_id']==task and r['condition']['policy']=='full_kv'
                                     and r['condition']['constraint_engine']=='none')
        cases.append(case)
    # Retain exact prompts/outputs and diagnostics; omit tokenized inputs from readable casebook.
    report=['# Failure casebook','Enclosing fences removed only; no extraction from prose or JSON repair. Cases are illustrative, not prevalence estimates.']
    for case in cases:
        r=case['record'];c=r['condition']
        report += ['','## '+case['title'],f"Model: {NAMES[c['model']['id']]} · task: {c['task_id']}",
                   f"Study: {r['study_id']} · attempt: {r['attempt_id']}",
                   f"Policy: {c['policy']} · retained KV: {c['retention']} · decoder: none",
                   'Classification: '+taxonomy(r),'','### Exact prompt','~~~~text',r['prompt'],'~~~~',
                   '### Output (fences removed)','~~~~text',strip_fences(r.get('normalized_output',r['output'])),'~~~~',
                   '### Evaluator diagnostics','~~~~json',json.dumps(r.get('normalized_errors',r['errors']),indent=2),'~~~~']
        if 'full_control' in case:
            b=case['full_control']
            report += ['### Matched full-context control',f"Attempt: {b['attempt_id']} · correct: {b['success']}",
                       '~~~~text',strip_fences(b.get('normalized_output',b['output'])),'~~~~']
    (out/'FAILURE_CASES.md').write_text('\n'.join(report)+'\n')
    summary = [
        '# Structured-output study figures',
        '',
        'All plots use enclosing-fence-normalized scores; no JSON repair or prose extraction.',
        'Full correctness = schema_ok AND bfcl_task_ok for BFCL; schema_ok for JSONSchemaBench and SchemaBench.',
        'Only structured output is included. Full-context plots use no XGrammar. API context is provider-managed.',
        'Denominator = normally completed tasks. Pilots, superseded retries, relaxed controls, and October legacy tasks are excluded.',
        'Full-context selection: latest measured run for each model/task, selected without looking at success. The selected baseline has no incomplete records.',
        'Qwen3-14B and Mistral-24B use the November 3 partial run; Qwen3-8B and Mistral-7B use November 2. Closed models use the API run.',
        'These are sampled/adapted corpora. Unequal open-model task coverage prevents interpreting this as a fair leaderboard.',
        'SchemaBench may use an augmented verification schema (e.g. exact special-token equality) beyond the model-facing schema.',
        '',
        '## Full-context correctness',
        '| Model | Overall | JSONSchemaBench | SchemaBench | BFCL |',
        '|---|---:|---:|---:|---:|',
    ]
    for model in opens + closed:
        subsets = [[r for r in base if r['condition']['model']['id']==model
                    and (bench=='Overall' or r['benchmark']==bench) and r['completion']=='complete']
                   for bench in ['Overall']+BENCHMARKS]
        summary.append('| '+NAMES[model]+' | '+' | '.join(
            f"{sum(r['success'] for r in xs)}/{len(xs)} ({100*sum(r['success'] for r in xs)/len(xs):.1f}%)"
            for xs in subsets)+' |')
    summary += ['', '## Reading the taxonomy',
                'Exclusive first failed layer: malformed JSON, else schema failure, else BFCL semantic failure. This avoids counting one response multiple times.',
                'A schema failure can also have a wrong BFCL answer; the chart assigns it to the schema layer.',
                '', '## Eviction findings',
                'The primary eviction plot is unconstrained; the companion plot holds XGrammar enabled. Never pool decoder settings.',
                'Each compressed record is paired with its same-model/task/decoder full-KV control from November 2, even when a newer full-context run exists.',
                'Both responses must complete for accuracy comparisons. The figures show completed/matched coverage beside every row.',
                'Full controls recur across settings, so pair rows are not independent observations. Small samples and timeout censoring limit inference.',
                'Retention means KV entries kept, not context-window size or weight quantization. This is evidence about these FIFO/H2O implementations, not all compression methods.',
                '', '### Unconstrained pairs pooled across measured models (descriptive only)',
                '| Benchmark | Policy | KV kept | Completed/matched | Full correct | Evicted correct | Lost/gained |',
                '|---|---|---:|---:|---:|---:|---:|']
    for benchmark in BENCHMARKS:
        for policy in ['fifo','h2o']:
            for retention in [.75,.5,.25]:
                xs=[x for x in pairs if x['benchmark']==benchmark and x['decoder']=='none'
                    and x['policy']==policy and x['retention']==retention]
                totals={k:sum(x[k] for x in xs) for k in
                        ['matched','both_complete','full_pass','evicted_pass','lost','gained']}
                n=totals['both_complete']
                summary.append(f"| {benchmark} | {policy.upper()} | {int(retention*100)}% | {n}/{totals['matched']} | "
                               f"{totals['full_pass']}/{n} | {totals['evicted_pass']}/{n} | {totals['lost']}/{totals['gained']} |")
    summary += ['', '## Files',
                '- full_context_open.png / .pdf: open-model full context.',
                '- full_context_closed.png / .pdf: API full context.',
                '- error_taxonomy.png / .pdf: exclusive error categories by model and benchmark.',
                '- eviction_none.png / .pdf: pooled two-panel eviction comparison without constraints.',
                '- eviction_xgrammar.png / .pdf: pooled two-panel eviction comparison with XGrammar.',
                '- FAILURE_CASES.md: seven exact prompts, outputs, diagnostics and paired controls.',
                '- statistics.json: counts and source attempt IDs for every selected baseline and eviction pair.',
                '', '## Suggested cases to discuss',
                '- Qwen3-14B / sb-escape-553: literal control character makes JSON invalid.',
                '- Mistral-24B / jsb-Github_hard-o21352: valid JSON but UUID pattern violation.',
                '- GPT / jsb-Glaiveai2K-calculate_volume_82c6c066: oneOf fails because both radius branches match.',
                '- Qwen3-14B / bfcl-simple_python_267: schema-valid location string fails the BFCL reference match. Inspect benchmark strictness as well as model reasoning.',
                '- Claude / sb-escape-582: exact special-token preservation fails the augmented verification schema.',
                '- Qwen3-14B / bfcl-simple_python_172: H2O at 25% changes R vs Adams to case_123 while preserving schema validity.',
                '- Qwen3-8B / bfcl-parallel_182: H2O at 75% changes a requested contribution of 200 to 1000; full context is correct.',
                '', 'No new model calls or GPU runs were made.']
    (out/'README.md').write_text('\n'.join(summary)+'\n')
    print(json.dumps(errors,indent=2))


if __name__=='__main__':main()
