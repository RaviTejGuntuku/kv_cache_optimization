"""Freeze a local result snapshot and rescore completed documents without editing raw data."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from implementation import feature_coverage60_scoring as scoring
from implementation.run_semantic_tasks import parse_json


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, default=str)


def snapshot(source, destination):
    destination.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    files = sorted(p for p in source.rglob('*') if p.is_file() and 'report' not in p.relative_to(source).parts)
    inventory = []
    for path in files:
        relative = path.relative_to(source)
        target = destination / 'raw' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if sys.platform == 'darwin':
            subprocess.run(['cp', '-c', str(path), str(target)], check=True)
        else:
            shutil.copy2(path, target)
        inventory.append(dict(path=relative.as_posix(), bytes=target.stat().st_size, sha256=checksum(target)))
    # Freeze source tasks and scorer alongside the raw measurement snapshot.
    evidence = [Path('experiments/specs/feature_coverage60_candidate/tasks.json'),
                Path('implementation/feature_coverage60_scoring.py'),
                Path('implementation/targeted_semantic_scoring.py'),
                Path('experiments/specs/targeted_semantic60/semantic_rubrics.json'),
                Path(__file__).resolve().relative_to(Path.cwd())]
    for path in evidence:
        target = destination / 'provenance' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write(destination / 'snapshot.json', dict(cohort='v2', source=str(source.resolve()),
          started_at=started, completed_at=datetime.now(timezone.utc).isoformat(),
          snapshot_scope='All locally synced raw files; derived report excluded. Live source may continue after snapshot.',
          source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), files=inventory))


def rescore(task, row):
    wire = row.get('output') if row.get('status') in {'valid_completion', 'schema_invalid', 'invalid_json'} else None
    if wire is None:
        return dict(status='unscored', passed=None, reason='no_complete_document')
    match = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', wire, re.DOTALL | re.IGNORECASE)
    if match:
        wire = match.group(1)
    try:
        return scoring.score(task, parse_json(wire))
    except (ValueError, TypeError) as error:
        return dict(status='unscored', passed=None, reason='uninterpretable_document', error=str(error))


def sweep(destination):
    tasks = {t['id']: t for t in json.loads((destination / 'provenance/experiments/specs/feature_coverage60_candidate/tasks.json').read_text())['tasks']}
    rows = []
    for path in sorted((destination / 'raw/main').glob('*/rep-*/evaluations/*.json')):
        raw = json.loads(path.read_text())
        score = rescore(tasks[raw['id']], raw)
        rows.append(dict(id=raw['id'], model=raw['model'], system=raw['system'], condition=raw['condition'],
                         repetition=raw['repetition'], status=raw['status'], schema_valid=raw.get('schema_valid'),
                         raw_result=path.relative_to(destination).as_posix(), raw_sha256=checksum(path),
                         saved_score=raw.get('semantic_score'), sweep_score=score,
                         disposition_changed=raw.get('semantic_score', {}).get('passed') != score.get('passed')))
    groups = defaultdict(list)
    for row in rows:
        groups[(row['model'], row['system'], row['condition'])].append(row)
    summaries = []
    for (model, system, condition), selected in sorted(groups.items()):
        summaries.append(dict(model=model, system=system, condition=condition, observed=len(selected), scheduled=60,
            pending=60-len(selected), schema_valid=sum(r['schema_valid'] is True for r in selected),
            semantic_pass=sum(r['sweep_score'].get('passed') is True for r in selected),
            semantic_fail=sum(r['sweep_score'].get('passed') is False for r in selected),
            semantic_unknown=sum(r['sweep_score'].get('passed') is None for r in selected),
            outcomes=dict(Counter(r['status'] for r in selected)),
            score_statuses=dict(Counter(r['sweep_score'].get('status') for r in selected))))
    write(destination / 'semantic_sweep.json', dict(cohort='v2', checked_at=datetime.now(timezone.utc).isoformat(),
        observed=len(rows), scheduled=1200, pending=1200-len(rows),
        changed_dispositions=sum(r['disposition_changed'] for r in rows),
        note='Automatic source-rubric sweep, not a human/model semantic adjudication. Schema validity is separate. Refusals and incomplete outputs remain unscored.',
        groups=summaries, rows=rows))
    lines = ['# V2 semantic sweep', '', f'{len(rows)}/1,200 scheduled evaluations captured; {1200-len(rows)} pending at snapshot.', '',
             'Automatic rescoring of unchanged completed outputs. No generation retries. Cold/resident are separate executions, not independent tasks. Refusals/deadlines have no complete document and are unscored.', '',
             '| Model | Method | Cache | Observed | Schema valid | Semantic pass | Fail | Unknown |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for group in summaries:
        lines.append('| ' + ' | '.join(str(group[k]) for k in ('model','system','condition','observed','schema_valid','semantic_pass','semantic_fail','semantic_unknown')) + ' |')
    (destination/'semantic_summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(observed=len(rows), pending=1200-len(rows), changed_dispositions=sum(r['disposition_changed'] for r in rows), groups=summaries), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    args = p.parse_args()
    snapshot(args.source, args.destination)
    sweep(args.destination)


if __name__ == '__main__':
    main()
