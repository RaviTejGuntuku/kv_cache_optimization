"""Exact acceptance comparison against three earlier frozen compiler snapshots."""
import json
from collections import Counter
from pathlib import Path
root = Path(__file__).resolve().parent
current = json.loads((root / 'all-results.json').read_text())
comparisons = []
for snapshot in [root.parent / 'before', root.parent, root.parent / 'final']:
    previous = json.loads((snapshot / 'all-results.json').read_text())
    old = {(r['suite'], r['id']): r for r in previous['rows']}
    rows = []
    for row in current['rows']:
        before = old[(row['suite'], row['id'])]
        assert before['schema_sha256'] == row['schema_sha256']
        assert before['profile'] == row['profile']
        rows.append(dict(id=row['id'], suite=row['suite'], schema_sha256=row['schema_sha256'], profile=row['profile'], identical_raw_response=before['stdout_sha256'] == row['stdout_sha256'], before=before['result'], after=row['result'], transition=('compiled' if before['compiled'] else 'rejected') + ' -> ' + ('compiled' if row['compiled'] else 'rejected')))
    summary = {suite: dict(identical_raw_responses=sum(r['identical_raw_response'] for r in rows if r['suite'] == suite), transitions=dict(Counter(r['transition'] for r in rows if r['suite'] == suite)), changed=[r for r in rows if r['suite'] == suite and r['before'] != r['after']]) for suite in current['metadata']['profiles']}
    comparisons.append(dict(before_commit=previous['metadata']['source_commit'], before_compiler_sha256=previous['metadata']['compiler_sha256'], after_commit=current['metadata']['source_commit'], after_compiler_sha256=current['metadata']['compiler_sha256'], summary=summary, rows=rows))
(root / 'comparison.json').write_text(json.dumps(dict(scope='Compilation acceptance only; identical schemas and profiles; no runtime claims', comparisons=comparisons), indent=2) + '\n')
for comparison in comparisons:
    print(comparison['before_commit'], json.dumps(comparison['summary'], indent=2))
