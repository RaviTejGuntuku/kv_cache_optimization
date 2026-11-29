"""Describe the fixed main selection without using model outcomes."""
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
from jsonschema import Draft202012Validator
from benchmarking.grammar_headroom.experiment_inspector import detail, review_selection, schema_features

out = Path(__file__).parent
rows=[]
for key in review_selection()['final']:
    t=detail(key)['task'];f=schema_features(t['schema'])
    if set(f)&{'if','oneOf','anyOf','allOf','uniqueItems','not'}:group='Logical/collection constraints'
    elif 'pattern' in f:group='Pattern/value constraints'
    elif 'items' in f or len(f.get('properties',[]))>1:group='Nested/list extraction'
    else:group='Flat extraction controls'
    Draft202012Validator(t['schema']).validate(t['reference'])
    rows.append(dict(key=key,benchmark=t['benchmark'],upstream_id=t['upstream_id'],group=group,
                     features=list(f),schema_sha256=t.get('schema_sha256'),input_sha256=t.get('input_sha256')))
assert len(rows)==60
assert len({(r['benchmark'],r['upstream_id']) for r in rows})==60
summary=dict(tasks=60,by_benchmark=dict(Counter(r['benchmark'] for r in rows)),
             by_primary_group=dict(Counter(r['group'] for r in rows)),
             feature_counts=dict(Counter(f for r in rows for f in r['features'])),
             distinct_schema_count=len({json.dumps(detail(r['key'])['effective_schema'],sort_keys=True,default=str) for r in rows}),
             interpretation='Groups are structural, not empirical easy/hard labels. Feature counts include definitions and overlap. No model outcomes used.',tasks_detail=rows)
(out/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='tasks_detail'},indent=2))
