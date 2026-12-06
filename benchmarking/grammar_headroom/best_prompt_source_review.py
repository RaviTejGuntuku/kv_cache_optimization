"""User semantic adjudications, separate from immutable measurement artifacts."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('experiments/results/20261201_best_prompt_review')
LOCK = threading.Lock()


def key(value):
    return '\n'.join(str(value[k]) for k in ('cohort', 'model', 'task', 'method'))


def card_for(value, root):
    report = json.loads((root/'report.json').read_text())
    cohort = next(c for c in report['cohorts'] if c['id'] == value['cohort'])
    row = next(r for r in cohort['rows'] if r['model'] == value['model'] and r['task'] == value['task'])
    method = value['method']
    if type(method) is not int or method < 0:
        raise ValueError('Invalid method')
    return json.loads((root/row['file']).read_text())['cards'][method]


def load(root=ROOT):
    path = root/'user_source_reviews.json'
    records = json.loads(path.read_text()) if path.exists() else {}
    current = {}
    for k, value in records.items():
        try:
            if card_for(value, root)['raw_result_sha256'] == value['raw_result_sha256']:
                current[k] = value
        except (KeyError, IndexError, StopIteration):
            pass
    return current


def save(value, root=ROOT):
    if value.get('decision') not in ('pass', 'fail', 'classified', 'clear'):
        raise ValueError('Decision must be pass, fail, classified or clear')
    if not isinstance(value.get('note', ''), str) or len(value.get('note', '')) > 4000:
        raise ValueError('Invalid review note')
    try:
        card = card_for(value, root)
    except (KeyError, IndexError, StopIteration) as error:
        raise ValueError('Unknown result') from error
    if value.get('raw_result_sha256') != card['raw_result_sha256']:
        raise ValueError('Result changed; refresh before reviewing')
    if value['decision'] in ('pass','fail') and not card.get('output'):
        raise ValueError('Cannot source-review a missing completed output')
    record = {k:value[k] for k in ('cohort','model','task','method','decision','raw_result_sha256')}
    record.update(note=value.get('note',''), reviewed_at=datetime.now(timezone.utc).isoformat())
    path = root/'user_source_reviews.json'
    with LOCK:
        records = json.loads(path.read_text()) if path.exists() else {}
        if value['decision'] == 'clear': records.pop(key(value), None)
        else: records[key(value)] = record
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')
        os.replace(temporary, path)
    return record
