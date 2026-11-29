"""Compare the two frozen compiler snapshots on identical inputs and profiles."""
from collections import Counter
import json
from pathlib import Path

root = Path(__file__).resolve().parent
before = json.loads((root / 'before/all-results.json').read_text())
after = json.loads((root / 'all-results.json').read_text())
old = {(row['suite'], row['id']): row for row in before['rows']}
rows = []
for new in after['rows']:
    previous = old[(new['suite'], new['id'])]
    assert previous['schema_sha256'] == new['schema_sha256']
    assert previous['profile'] == new['profile']
    rows.append(dict(suite=new['suite'], id=new['id'], schema_sha256=new['schema_sha256'], profile=new['profile'], before=previous['result'], after=new['result'], transition=('compiled' if previous['compiled'] else 'rejected') + ' -> ' + ('compiled' if new['compiled'] else 'rejected')))
summary = {}
for suite in after['metadata']['profiles']:
    selected = [row for row in rows if row['suite'] == suite]
    summary[suite] = dict(total=len(selected), transitions=dict(Counter(row['transition'] for row in selected)), changed_results=[row for row in selected if row['before'] != row['after']])
result = dict(scope='Exact compilation-only before/after comparison; unchanged schemas and profiles; no generation claims', before_commit=before['metadata']['source_commit'], after_commit=after['metadata']['source_commit'], before_compiler_sha256=before['metadata']['compiler_sha256'], after_compiler_sha256=after['metadata']['compiler_sha256'], summary=summary, rows=rows)
(root / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(summary, indent=2))
