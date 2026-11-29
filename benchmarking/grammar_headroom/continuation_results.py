"""Read verified local continuation results for the results website."""
from functools import lru_cache
import csv
import hashlib
import json
from pathlib import Path

SOURCE = '20261112T203524Z__structured_generation_headroom_full'
FOLLOWUP = '20261113T180247Z__schema_continuations_full'
MODELS = {
    'Qwen/Qwen3-8B': 'Qwen3-8B', 'Qwen/Qwen3-14B': 'Qwen3-14B',
    'mistralai/Mistral-7B-Instruct-v0.3': 'Mistral-7B',
    'mistralai/Mistral-Small-24B-Instruct-2501': 'Mistral-Small-24B',
}
ARTIFACTS = {name+'.'+ext: 'image/png' if ext == 'png' else 'application/pdf'
             for name in ['outcomes_by_system', 'error_taxonomy_by_system',
                          'outcomes_by_model', 'error_taxonomy_by_model'] for ext in ['png', 'pdf']}
ARTIFACTS['constrained_timeouts_with_terminated_baseline.csv'] = 'text/csv'


def verified(root, pattern):
    seals = {x['path']: x['sha256'] for x in json.loads((root/'artifact_inventory.json').read_text())['files']}
    rows = {}
    for path in sorted(root.glob(pattern)):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != seals[str(path.relative_to(root))]:
            raise ValueError('Artifact checksum mismatch')
        row = json.loads(raw)
        if row['attempt_id'] in rows:
            raise ValueError('Duplicate attempt')
        rows[row['attempt_id']] = row
    return rows


@lru_cache(maxsize=1)
def records(base):
    root = Path(base)
    original = verified(root/SOURCE, 'raw/*/final.json')
    resumed = verified(root/FOLLOWUP, 'worker-*/raw/*/final.json')
    scored = {r['attempt_id']: r for r in json.loads((root/FOLLOWUP/'analysis/cases.json').read_text())}
    assert len(original) == 528 and len(resumed) == len(scored) == 53
    assert set(resumed) == set(scored) <= set(original)
    return original, resumed, scored


def outcome(row, scored):
    follow = scored.get(row['attempt_id'])
    if not follow:
        return row['status']
    result = follow['outcome']
    if result == 'valid_completion':
        return 'valid'
    if result == 'completed_invalid':
        return 'json_error' if any('kind' in e for e in follow['errors']) else 'schema_error'
    return result


@lru_cache(maxsize=4)
def tokenizer(model, revision):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)


def report(base):
    original, resumed, scored = records(str(base))
    index = {(r['model'], r['task_id'], r['system']): r for r in original.values()}
    schemas = {r['task_id']: {'id': r['task_id'], 'title': r['task']['title'],
                            'path': r['task']['schema_path']} for r in original.values()}
    causes = {r['attempt_id']: r['cause'] for r in csv.DictReader(
        (Path(base)/SOURCE/'analysis/completion_dive/cases.csv').open())}
    matches, reasoning, attempts = [], [], []
    for row in original.values():
        result = outcome(row, scored)
        item = dict(task_id=row['task_id'], model=row['model'], system=row['system'],
                    outcome=result, attempt_id=row['attempt_id'], original_status=row['status'],
                    cause=causes.get(row['attempt_id'], ''),
                    diagnostic=row.get('stop_reason') or '; '.join(
                        e.get('message', '') for e in (scored.get(row['attempt_id'], {}).get('errors')
                                                     or row.get('errors') or [])[:2]))
        attempts.append(item)
        if result == 'reasoning_wall_timeout':
            reasoning.append(item)
        if row['system'] == 'unconstrained' or result not in ['final_wall_timeout', 'reasoning_wall_timeout']:
            continue
        baseline = index[row['model'], row['task_id'], 'unconstrained']
        baseline_result = outcome(baseline, scored)
        if baseline_result in ['valid', 'schema_error', 'json_error']:
            matches.append(dict(item, unconstrained_outcome=baseline_result,
                                unconstrained_attempt_id=baseline['attempt_id']))
    assert len(matches) == 39 and len(reasoning) == 9
    assert sum(r['unconstrained_outcome'] == 'valid' for r in matches) == 20
    return dict(source=SOURCE, followup=FOLLOWUP, models=MODELS, schemas=schemas,
                matches=matches, reasoning=reasoning, attempts=attempts, initial_reasoning_schema_count=len({
                    r['task_id'] for r in original.values() if r['status'] == 'reasoning_incomplete'}),
                summary=json.loads((Path(base)/FOLLOWUP/'analysis/combined_outcomes/summary.json').read_text()))


def schema_details(base, task):
    original, resumed, scored = records(str(base))
    rows = [r for r in original.values() if r['task_id'] == task]
    if not rows:
        raise ValueError('Unknown schema')
    attempts = []
    for row in sorted(rows, key=lambda r: (list(MODELS).index(r['model']),
                                          ['unconstrained', 'xgrammar', 'llguidance'].index(r['system']))):
        follow = resumed.get(row['attempt_id'])
        reasoning = row.get('reasoning', {})
        added_reasoning = ''
        if follow and follow['additional_reasoning_tokens']:
            ids = [t for call in follow['calls'] if call['phase'] == 'reasoning' for t in call['output_ids']]
            added_reasoning = tokenizer(row['model'], row['revision']).decode(ids, skip_special_tokens=False)
        attempts.append(dict(attempt_id=row['attempt_id'], model=row['model'], system=row['system'],
                             outcome=outcome(row, scored), original_status=row['status'],
                             original_reasoning=reasoning.get('text', '') if isinstance(reasoning, dict) else reasoning,
                             additional_reasoning=added_reasoning,
                             original_output=row['output'], output=follow['output'] if follow else row['output'],
                             added_reasoning_tokens=follow['additional_reasoning_tokens'] if follow else 0,
                             added_final_tokens=follow['additional_final_tokens'] if follow else 0,
                             elapsed_seconds=follow['elapsed_seconds'] if follow else None,
                             followed_up=follow is not None,
                             stop_reason=follow['stop_reason'] if follow else row.get('stop_reason'),
                             compiler_warnings=row.get('compiler_warnings') or [],
                             backend_schema=row.get('normalized_schema'),
                             errors=scored[row['attempt_id']]['errors'] if follow else row.get('errors', [])))
    return dict(task_id=task, title=rows[0]['task']['title'], schema=rows[0]['schema'],
                source=rows[0]['task']['source'], schema_path=rows[0]['task']['schema_path'], attempts=attempts)
