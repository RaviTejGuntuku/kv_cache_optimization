"""Classify the frozen 24-schema cohort without changing source records or scores."""
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarking.grammar_headroom.analyze_schema_stress import verify
from benchmarking.grammar_headroom.schema_stress_protocol import parse_json, score

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'experiments/results/20261109T091632Z__schema_stress_full'
DEST = Path(__file__).resolve().parent
MODELS = ['Qwen3-8B', 'Qwen3-14B', 'Mistral-7B-Instruct-v0.3', 'Mistral-Small-24B-Instruct-2501']
SHORT = ['Qwen3-8B', 'Qwen3-14B', 'Mistral-7B', 'Mistral-24B']
CATEGORIES = ['Pass', 'Instance violates schema', 'Schema instead of instance', 'Invalid JSON response', 'Final token limit', 'Reasoning token limit']
COLORS = ['#239b83', '#df9941', '#aa60a7', '#cf5364', '#527eaa', '#a5bdd5']
# Observed response-format details, inspected in the complete saved final-call text.
FORMAT_DETAILS = {
    '08b49e19eab8837c5e6cce0f': 'Schema followed by prose label and instance; multiple output sections',
    '9a69a403879a3a1d73ddabd9': 'Fenced schema followed by explanatory prose',
    '0eb0ba2e68aba360ece6aa57': 'Fenced schema with comments and explanatory prose',
    'e5e8835389ceed4db7dc7a23': 'Schema with non-JSON comments',
}


def main():
    validation = verify(SOURCE)
    rows = []
    for path in sorted((SOURCE / 'raw').glob('*/final.json')):
        r = json.loads(path.read_text())
        if r['setting']['structure'] or r['setting']['constrained']:
            continue
        model = r['model']['id'].split('/')[-1]
        if r['status'] in ('valid', 'schema_error', 'escape_value_error'):
            recomputed = score(r['output'], r['schema'])
            assert all(recomputed[k] == r[k] for k in ('status', 'json_syntax_ok', 'schema_ok'))
        keywords = sorted({e['validator'] for e in r['errors'] if 'validator' in e})
        obj = parse_json(r['output']) if r.get('json_syntax_ok') else None
        # Observable root schema vocabulary, not an inferred model intention.
        schema_response = (isinstance(obj, dict) and obj.get('type') == 'object'
                           and isinstance(obj.get('properties'), dict)
                           and isinstance(obj.get('required'), list))
        if r['status'] == 'valid':
            category = 'Pass'
        elif r['status'] == 'incomplete':
            limited = [c['phase'] for c in r['calls'] if c['finish_reason'] == 'token_limit']
            assert len(limited) == 1
            category = 'Reasoning token limit' if limited[0] == 'reasoning' else 'Final token limit'
        elif not r['json_syntax_ok']:
            category = 'Invalid JSON response'
            assert r['attempt_id'] in FORMAT_DETAILS
        elif schema_response:
            category = 'Schema instead of instance'
        else:
            category = 'Instance violates schema'
        rows.append(dict(model=model, task=r['task']['task_id'], category=category,
                         status=r['status'], json_syntax_ok=r.get('json_syntax_ok'),
                         schema_ok=r.get('schema_ok'), keywords=keywords,
                         format_detail=FORMAT_DETAILS.get(r['attempt_id'], ''),
                         attempt_id=r['attempt_id'], errors=r['errors'],
                         call_endings=[dict(phase=c['phase'], finish=c['finish_reason']) for c in r['calls']],
                         result_url='http://127.0.0.1:8771/?v=8#study='+SOURCE.name+'&attempt='+r['attempt_id']))
    assert len(rows) == 96
    assert set(r['model'] for r in rows) == set(MODELS)
    assert all(len([r for r in rows if r['model'] == m]) == 24 for m in MODELS)
    assert len({(r['model'], r['task']) for r in rows}) == 96
    counts = {m: dict(collections.Counter(r['category'] for r in rows if r['model'] == m)) for m in MODELS}
    keyword_order = ['required', 'oneOf', 'anyOf', 'type', 'pattern', 'additionalProperties', 'minItems', 'minimum', 'maxLength', 'enum', 'not']
    assert set(k for r in rows for k in r['keywords']) == set(keyword_order)
    heat = np.array([[sum(k in r['keywords'] for r in rows if r['model'] == m) for m in MODELS] for k in keyword_order])
    (DEST / 'classifications.json').write_text(json.dumps(dict(source_run=SOURCE.name, validation=validation, counts=counts, rows=rows), indent=2)+'\n')
    with (DEST / 'classifications.csv').open('w', newline='') as f:
        fields = ['model', 'task', 'category', 'status', 'json_syntax_ok', 'schema_ok', 'keywords', 'format_detail', 'attempt_id', 'errors', 'call_endings', 'result_url']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in rows:
            writer.writerow({**r, 'keywords': '; '.join(r['keywords']), 'errors': json.dumps(r['errors']), 'call_endings': json.dumps(r['call_endings'])})
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={'width_ratios': [1.35, 1]})
    fig.suptitle('Unconstrained generation: where the four models fail', x=.04, ha='left', fontsize=20, weight='bold')
    fig.text(.04, .91, '24 schemas per model · 96 model–schema outcomes · full context · reasoning enabled · no token masks', fontsize=12, color='#4a5568')
    left = np.zeros(4)
    for category, color in zip(CATEGORIES, COLORS):
        values = np.array([counts[m].get(category, 0) for m in MODELS])
        a.barh(range(4), values, left=left, color=color, label=category, height=.55)
        for y, (v, x) in enumerate(zip(values, left)):
            if v: a.text(x+v/2, y, str(v), ha='center', va='center', color='white' if category != 'Reasoning token limit' else '#16304a', weight='bold')
        left += values
    a.set(yticks=range(4), yticklabels=SHORT, xlim=(0,24), xticks=range(0,25,4), xlabel='Schemas (each row totals 24)', title='A  One outcome per schema')
    a.invert_yaxis(); a.set_axisbelow(True); a.grid(axis='x', alpha=.15)
    a.legend(loc='upper left', bbox_to_anchor=(0,-.17), ncol=2, frameon=False, fontsize=10)
    im=b.imshow(heat, cmap='YlOrRd', vmin=0, vmax=max(heat.max(),1), aspect='auto')
    labels=['Missing required field', 'oneOf branch mismatch', 'anyOf branch mismatch', 'Wrong JSON type', 'Regex / pattern violation', 'Forbidden extra field', 'Too few array items', 'Below numeric minimum', 'String too long', 'Disallowed enum value', 'Forbidden by not']
    b.set(xticks=range(4), xticklabels=SHORT, yticks=range(len(labels)), yticklabels=labels, title='B  Schema diagnostics (overlapping)')
    b.tick_params(axis='x', labelrotation=25)
    for i in range(len(labels)):
        for j in range(4): b.text(j,i,str(heat[i,j]),ha='center',va='center',color='white' if heat[i,j]>heat.max()*.55 else '#25324a',fontsize=10)
    fig.text(.04,.055,'A: recorded scoring retained; enclosing Markdown fences are removed only when they wrap the whole response.',fontsize=10,color='#4a5568')
    fig.text(.04,.03,'B: counts of schemas with each top-level validator error; includes schema-as-answer cases. Parse failures and cutoffs excluded.',fontsize=10,color='#4a5568')
    fig.subplots_adjust(left=.13,right=.98,top=.82,bottom=.27,wspace=.8)
    for ext in ('png','pdf'):fig.savefig(DEST / ('error_taxonomy.'+ext), dpi=180, facecolor='white')
    plt.close(fig)
    # A schema-by-model view makes all 96 classifications individually visible.
    tasks=sorted({r['task'] for r in rows},key=lambda t:int(t.rsplit('-',1)[1]))
    matrix=np.array([[CATEGORIES.index(next(r['category'] for r in rows if r['model']==m and r['task']==t)) for m in MODELS] for t in tasks])
    from matplotlib.colors import ListedColormap, BoundaryNorm
    fig,ax=plt.subplots(figsize=(9,12));ax.imshow(matrix,cmap=ListedColormap(COLORS),norm=BoundaryNorm(np.arange(-.5,6),6),aspect='auto')
    ax.set(xticks=range(4),xticklabels=SHORT,yticks=range(24),yticklabels=[t.replace('benchmark-stress-','Schema ') for t in tasks],title='Unconstrained outcome per schema and model')
    marks=['PASS','SCHEMA','SCHEMA COPY','NON-JSON','FINAL LIMIT','REASON LIMIT']
    for i in range(24):
        for j in range(4):ax.text(j,i,marks[matrix[i,j]],ha='center',va='center',fontsize=8,color='white')
    fig.tight_layout();fig.savefig(DEST/'schema_matrix.png',dpi=180);plt.close(fig)
    print(json.dumps(counts,indent=2));print('Keyword counts:',dict(zip(keyword_order,heat.sum(axis=1).tolist())))


if __name__ == '__main__':
    main()
