"""Validate provisional corpus integrity; does not certify semantic rubrics."""
import hashlib
import json
from pathlib import Path
from build import Validator, digest, parse

here = Path(__file__).resolve().parent
manifest = json.loads((here / 'tasks.json').read_text())
tasks = manifest['tasks']
assert len(tasks) == 60
assert len({t['id'] for t in tasks}) == 60
assert len({t['schema_sha256'] for t in tasks}) == 60
old = json.loads((here.parents[2] / 'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
assert not {t['upstream_id'] for t in tasks} & {t['upstream_id'] for t in old}
assert not {t['schema_sha256'] for t in tasks} & {digest(t['schema']) for t in old}
for t in tasks:
    assert digest(t['schema']) == t['schema_sha256']
    assert hashlib.sha256(t['input_text'].encode()).hexdigest() == t['input_sha256']
    assert digest(t['upstream_record']) == t['upstream_record_sha256']
    if t['original_record_line']:
        assert json.loads(t['original_record_line']) == t['upstream_record']
    assert Validator(t['schema']).is_valid(t['reference']), t['id']
    r = t['upstream_record']
    if t['suite'] == 'benchson_train':
        assert t['input_text'] == r['description']
        assert t['schema'] == parse(r['schema'])
        assert t['reference'] == parse(r['reference_json'])
    elif t['suite'] == 'mdonigian':
        assert t['input_text'] == r['prompt']
        assert t['schema'] == parse(r['schema'])
        assert t['reference'] == r['reference_output']
    elif t['suite'] == 'llmstructbench2':
        assert t['input_text'] == r['email_text']
        assert t['reference'] == parse(r['ground_truth'])
    else:
        assert t['input_text'] == r['context'] + '\n\n' + r['question']
        assert t['schema'] == parse(r['json_schema'])
        assert t['reference'] == parse(r['ground_truth'])
assert manifest['status'] == 'PROVISIONAL_NOT_FROZEN'
print('PASS: 60 unique new IDs/schemas; original records/inputs preserved; hashes and reference validation checked. Source sufficiency and compiler support NOT certified.')
