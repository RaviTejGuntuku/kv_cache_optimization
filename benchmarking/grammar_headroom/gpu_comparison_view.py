"""Read-only, provenance-preserving website view of the frozen GPU comparison."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json
from decimal import Decimal
from implementation.run_semantic_tasks import exact_json

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'experiments/results/pilot_20261126_gpu30'
SYSTEMS={'ours_local_masks':'Ours','plain':'Unconstrained','xgrammar':'XGrammar fixed order',
         'xgrammar_any_order':'XGrammar any order','llguidance':'llguidance strict','jsonformer':'JSONformer (capped)'}


SUPPLEMENTAL_FOCUS={'D13':'Builder job progress and common fields','D15':'GeoJSON LineString coordinates',
    'D19':'STAC metadata and matching extension URLs','D17':'Recursive installation/dependency report',
    'D14':'DataPackage licenses, contributors and resource metadata',
    'D12-core-fields':'Matching institution identifiers (extracted subschema)'}


REJECTION_REVIEW={
    'T20':('Unique records containing nested treatment arrays', 'Current policy excludes nested arrays from unique item domains. This is a construction/capacity limitation, not a claim that this particular schema is intractable. Bounded nested collections deserve a separate support decision.'),
    'T21':('Legacy tuple syntax without a declared legacy dialect', 'Array-valued items is invalid under our default Draft 2020-12 interpretation. Explicit Draft-07 reaches a missing tuple-adapter rule. Dialect clarification and adapter work are separate from generation hardness.'),
    'T22':('Simple negative-lookahead key rule', 'Correction: the measured rejection is lookaround syntax, not overlapping key rules. The pattern excludes names starting with @@ and is DFA-expressible. An equivalent no-lookahead rewrite then encounters a separate open pattern-dictionary construction gap.'),
    'T23':('Avro: redundant choice wrappers and finite exclusion', 'The first rejection is same-instance composition through singleton oneOf wrappers. Removing the two wrappers reaches a reference-based finite-exclusion gap. User decision: retain the composition boundary, including this easy instance; do not add normalization exceptions to admit it. The diagnostic rewrite is not an accepted schema-policy change.'),
    'T24':('Missing external reference bundle', 'The source refers to base-04.json, but the supplied dependency registry is empty. Rejection avoids silently dropping constraints. Supplying the dependency may expose further compatibility gaps; it is not a demonstrated successful compilation.')}


def focus(task):
    if task['id'] in REJECTION_REVIEW:return REJECTION_REVIEW[task['id']][0]
    return task.get('focus',task.get('name',SUPPLEMENTAL_FOCUS.get(task['id'],task['id'])))


def digest(schema):return hashlib.sha256(json.dumps(schema,sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def tasks():
    return sum([json.loads((ROOT/p).read_text())['tasks'] for p in
                ['docs/benchmark_contract_tasks/tasks.json','docs/v26_corpus_smoke/tasks.json']],[])


@lru_cache(maxsize=1)
def raw_rows():
    rows={}
    for name in ['primary.json','supplemental.json','jsonformer-capped-primary.json','jsonformer-capped-supplemental.json']:
        raw=json.loads((RUN/name).read_text(),parse_float=Decimal)
        for row in raw['results']:
            if (row['system']=='jsonformer')!=name.startswith('jsonformer-capped'):continue
            assert row['schema_sha256']==next(t['schema_sha256'] for t in tasks() if t['id']==row['id'])
            rows[row['id'],row['system']]=dict(row,artifact=name)
    assert len(rows)==180
    return rows


@lru_cache(maxsize=1)
def history():
    from benchmarking.grammar_headroom.continuation_results import records,outcome,SOURCE,FOLLOWUP
    by_hash={digest(t['schema']):t for t in tasks()}
    original,_,scored=records(str(ROOT/'experiments/results'))
    old=json.loads((ROOT/'experiments/specs/structured_generation_headroom/suite44/tasks.json').read_text())
    rows=[]
    for task in old:
        schema=json.loads((ROOT/task['schema_path']).read_text())
        latest=by_hash.get(digest(schema))
        failures=Counter(outcome(r,scored) for r in original.values() if r['task_id']==task['task_id'] and outcome(r,scored)!='valid')
        rows.append(dict(id=task['task_id'],title=task['title'] or task['task_id'],failures=dict(failures),
                         latest_task=latest['id'] if latest else None,
                         url='/continuations#schema='+task['task_id']))
    diagnostic=[]
    for task in json.loads((ROOT/'docs/targeted_contract_stress/tasks.json').read_text())['tasks']:
        match=by_hash.get(digest(task['schema']))
        diagnostic.append(dict(id=task['id'],title=task['name'],latest_task=match['id'] if match else None,
            same_request=bool(match and task['input']['prompt_or_description']==match['input']['prompt_or_description'])))
    return dict(source=SOURCE,followup=FOLLOWUP,original=rows,diagnostic=diagnostic,
                failure_schemas=sum(bool(r['failures']) for r in rows),
                schema_overlap=sum(r['latest_task'] is not None for r in rows))


def overview():
    report=json.loads((RUN/'summary.json').read_text())
    return dict(systems=SYSTEMS,summary=report['summary'],history=history(),tasks=[dict(
        id=t['id'],focus=focus(t),benchmark=t.get('benchmark'),
        target=t['target_outcome'],schema_origin=t.get('schema_origin','original'),
        task_origin=t.get('task_origin','original'),results=[r for r in report['results'] if r['id']==t['id']]) for t in tasks()])


def detail(task_id):
    task=next((t for t in tasks() if t['id']==task_id),None)
    if task is None:raise ValueError('Unknown task')
    results=[]
    for system in SYSTEMS:
        row=raw_rows()[task_id,system]
        results.append(dict(row,display_output=row.get('wire',row.get('partial_wire',
            exact_json(row['result']['value']) if row['result']['status']=='success' else '(No completed document)'))))
    from implementation.live_comparison import baseline_prompt
    return dict(task=task,display_title=focus(task),rejection_review=REJECTION_REVIEW.get(task_id,('',None))[1],results=results,baseline_prompt=baseline_prompt(task,True))
