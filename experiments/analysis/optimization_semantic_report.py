"""Correctness-only comparison of synced optimization outputs and frozen baselines.

Run with python -m experiments.analysis.optimization_semantic_report NEW_ROOT --out OUT.
Raw records are never modified. Historical timing is deliberately not read.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from experiments.analysis.targeted60_adjudication import output_hash
from implementation.run_semantic_tasks import parse_json
from implementation.targeted_semantic_scoring import score

TASKS = Path('experiments/specs/targeted_semantic60/tasks.json')
HISTORY = Path('experiments/results/20261129_targeted60_l40s')
REVIEWS = Path('experiments/specs/targeted_semantic60/manual_review.json')
SYSTEMS = ('ours', 'xgrammar_ordered', 'llguidance', 'unconstrained')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_identity(manifest, task_bytes_hash, expected_model=None):
    if manifest.get('task_manifest_sha256') != task_bytes_hash:
        raise ValueError('Task manifest hash mismatch')
    identity = (manifest.get('model'), manifest.get('model_revision', manifest.get('revision')))
    if not all(identity) or (expected_model and identity != expected_model):
        raise ValueError(f'Model/revision mismatch: {identity} != {expected_model}')
    if manifest.get('reasoning') is not False:
        raise ValueError('This comparison requires reasoning off')
    return identity


def evaluate(row, task, reviews, scorer=score):
    for field, task_field in (('schema', 'schema'), ('original_input', 'input')):
        if field in row and digest(row[field]) != digest(task[task_field]):
            raise ValueError(f'{row["id"]}: {field} mismatch')
    # Missing schema/input on compiler rejections is attested by the manifest hash.
    output = row.get('output')
    automatic = {'status': 'unscored', 'passed': None, 'reason': 'no_document'}
    parse_status = 'no_document'
    if output is not None and output != '':
        try:
            value = parse_json(output) if isinstance(output, str) else output
        except (ValueError, TypeError) as exc:
            parse_status = 'unparseable'
            automatic = {'status': 'unscored', 'passed': None, 'reason': 'unparseable_output', 'detail': str(exc)}
        else:
            parse_status = 'parsed'
            automatic = scorer(task, value)
    matching = [r for r in reviews if r['task'] == row['id'] and r['system'] == row['system']
                and r['output_sha256'] == output_hash(output)] if output is not None else []
    if len({r['status'] for r in matching}) > 1:
        raise ValueError(f'Conflicting active adjudications: {row["id"]}/{row["system"]}')
    decision = matching[0] if matching else None
    passed = decision['status'] == 'semantic_pass' if decision else automatic.get('passed')
    semantic = 'pass' if passed is True else 'fail' if passed is False else 'needs_review' if output not in (None, '') else 'unavailable'
    schema = 'pass' if row.get('schema_valid') is True else 'fail' if row.get('schema_valid') is False else 'unavailable'
    return dict(task=row['id'], system=row['system'], status=row['status'], schema=schema,
                semantic=semantic, automatic_semantic=automatic, adjudication=decision,
                output_sha256=output_hash(output) if output is not None else None,
                parse_status=parse_status, generation_ran=row.get('generation_ran', False),
                schema_sha256=digest(task['schema']), input_sha256=digest(task['input']),
                condition=row.get('condition'), repetition=row.get('repetition', 0))


def transition(old, new):
    if old not in ('pass', 'fail') or new not in ('pass', 'fail'):
        return 'not_comparable'
    return {('fail', 'pass'): 'repaired', ('pass', 'fail'): 'regressed',
            ('pass', 'pass'): 'stable_pass', ('fail', 'fail'): 'persistent_failure'}[(old, new)]


def totals(rows, scheduled):
    return dict(scheduled=scheduled, observed=len(rows), pending=scheduled-len(rows),
                outcomes=dict(Counter(r['status'] for r in rows)),
                schema=dict(Counter(r['schema'] for r in rows)),
                semantic=dict(Counter(r['semantic'] for r in rows)),
                parsed_documents=sum(r['parse_status'] == 'parsed' for r in rows),
                generation_started=sum(r['generation_ran'] is True for r in rows),
                generation_start_unknown=sum(r['generation_ran'] is None for r in rows),
                compiler_rejections=sum(r['status'] == 'compiler_rejection' for r in rows),
                skipped_known_rejections=sum(r['status'] == 'not_run_known_rejection' for r in rows),
                rejected_or_skipped_known_rejection=sum(r['status'] in ('compiler_rejection', 'not_run_known_rejection') for r in rows),
                joint_pass=sum(r['schema'] == r['semantic'] == 'pass' for r in rows))


def build_report(new_root, history=HISTORY, tasks_path=TASKS, reviews_path=REVIEWS):
    tasks = {t['id']: t for t in read(tasks_path)['tasks']}
    task_hash = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    manifest = read(new_root / 'manifest.json')
    identity = check_identity(manifest, task_hash)
    selected = manifest['tasks']
    if len(selected) != len(set(selected)) or not set(selected) <= tasks.keys():
        raise ValueError('Unknown or duplicate scheduled task IDs')
    review_profile = read(reviews_path) if reviews_path.exists() else {}
    reviews = review_profile.get('decisions', [])
    historical = []
    seen = set()
    for shard in sorted(history.glob('shard-*')):
        old_manifest = read(shard / 'manifest.json')
        check_identity(old_manifest, task_hash, identity)
        for path in sorted(shard.glob('rep-*/evaluations/*.json')):
            row = read(path)
            if row['id'] not in selected:
                continue
            if row['id'] not in old_manifest['tasks'] or row['system'] not in SYSTEMS:
                raise ValueError(f'Unexpected historical cell: {path}')
            key = (row['id'], row['system'], row['repetition'], row['condition'])
            if key in seen:
                raise ValueError(f'Duplicate historical cell: {key}')
            seen.add(key)
            historical.append({**evaluate(row, tasks[row['id']], reviews), 'source': str(path)})
    primary = {(r['task'], r['system']): r for r in historical if r['repetition'] == 2 and r['condition'] == 'resident'}
    current = {}
    for path in sorted((new_root / 'evaluations').glob('*.json')):
        row = read(path)
        if row['id'] not in selected or row['system'] != 'ours' or row['id'] in current:
            raise ValueError(f'Unexpected or duplicate new cell: {path}')
        current[row['id']] = {**evaluate(row, tasks[row['id']], reviews), 'source': str(path)}
    comparisons = []
    sensitivity = []
    for task in selected:
        new = current.get(task)
        for system in SYSTEMS:
            old = primary.get((task, system))
            comparisons.append(dict(task=task, historical_system=system,
                                     schema_transition=transition(old['schema'], new['schema']) if old and new else 'missing_cell',
                                     semantic_transition=transition(old['semantic'], new['semantic']) if old and new else 'missing_cell',
                                     old_status=old['status'] if old else None, new_status=new['status'] if new else None,
                                     old_schema=old['schema'] if old else None, new_schema=new['schema'] if new else None,
                                     old_semantic=old['semantic'] if old else None, new_semantic=new['semantic'] if new else None))
            cells = [r for r in historical if r['task'] == task and r['system'] == system]
            sensitivity.append(dict(task=task, system=system, **totals(cells, 6)))
    return dict(protocol='optimization-correctness-comparison-v1', model=identity[0], revision=identity[1],
                task_manifest_sha256=task_hash, tasks=selected,
                historical_primary='repetition 2 / resident, frozen historical source-audit cohort; all historical cells previously exposed',
                limitations=['Historical correctness comparison, not a paired timing experiment.',
                             'Semantic scores are conservative source/reference fact checks, not a complete oracle.',
                             'Unparseable outputs need review; schema failure does not imply semantic failure.',
                             'Missing/no-document results remain separate from factual failures.',
                             'Historical repeats are sensitivity evidence, not retries or independent tasks.'],
                scorer_sha256=hashlib.sha256(Path('implementation/targeted_semantic_scoring.py').read_bytes()).hexdigest(),
                review_profile_path=str(reviews_path),
                review_profile=review_profile.get('cohort_profile'),
                reviews_sha256=hashlib.sha256(reviews_path.read_bytes()).hexdigest() if reviews_path.exists() else None,
                current=totals(list(current.values()), len(selected)),
                historical={s: totals([r for (_, system), r in primary.items() if system == s], len(selected)) for s in SYSTEMS},
                comparisons=comparisons, current_records=list(current.values()),
                historical_primary_records=list(primary.values()), historical_sensitivity=sensitivity)


def native_stream_trace(call, vocabulary=None):
    """Inspect saved bytes and choices; never reconstruct missing logits or masks."""
    if call.get('protocol') != 'json-byte-stream-v1':
        return None
    steps = call.get('mask_metrics', {}).get('per_step', [])
    wire_hex = call.get('output_bytes_hex')
    if wire_hex is None:
        return dict(available=False, reason='Full output bytes were not recorded.')
    try:
        wire = bytes.fromhex(wire_hex)
    except ValueError:
        return dict(available=False, reason='Recorded output bytes are malformed.')
    vocab = (vocabulary or {}).get('vocabulary', [])
    eos = (vocabulary or {}).get('eos_id')

    def token_info(token):
        result = dict(id=token)
        if token is not None and token == eos:
            return dict(result, label='EOS', bytes_hex='', visible='[EOS]')
        if isinstance(token, int) and 0 <= token < len(vocab):
            piece = bytes(vocab[token])
            result.update(bytes_hex=piece.hex(), visible=json.dumps(piece.decode('utf-8', errors='backslashreplace'), ensure_ascii=False))
        else:
            result['visible'] = 'Token bytes unavailable'
        return result

    forced = defaultdict(list)
    for span in call.get('forced_spans', []):
        forced[span['after_sampled_tokens']].append(span)
    events = []
    warnings = []
    for index in range(len(steps) + 1):
        spans = forced.get(index, [])
        end = steps[index].get('prefix_bytes') if index < len(steps) else len(wire)
        lengths = [len(span['bytes']) for span in spans]
        start = end - sum(lengths) if isinstance(end, int) else None
        for span, size in zip(spans, lengths):
            piece = bytes(span['bytes'])
            matches = start is not None and 0 <= start <= len(wire) and wire[start:start + size] == piece
            if not matches:
                warnings.append('Forced span does not match the recorded full-wire offset.')
            events.append(dict(kind='forced', before_step=index, prefix_bytes=start,
                               bytes_hex=piece.hex(), visible=json.dumps(piece.decode('utf-8', errors='backslashreplace'), ensure_ascii=False),
                               token_ids=span.get('token_ids'), wire_matches=matches))
            if start is not None:
                start += size
        if index == len(steps):
            continue
        step = steps[index]
        offset = step.get('prefix_bytes')
        if not isinstance(offset, int) or not 0 <= offset <= len(wire):
            warnings.append('Sampled step prefix offset is absent or outside the recorded wire.')
        events.append(dict(kind='sampled', step=index, prefix_bytes=offset,
                           selected=token_info(step.get('token')), preferred=token_info(step.get('argmax_token')),
                           argmax_blocked=step.get('argmax_blocked'), removed_mass=step.get('removed_mass'),
                           allowed_tokens=step.get('allowed_tokens'), mask_sha256=step.get('mask_sha256')))
    return dict(available=True, vocabulary_available=bool(vocab), output_bytes_hex=wire_hex,
                events=events, warnings=warnings,
                note='Prefix offsets count full JSON wire bytes, including deterministic spans. Token strings are JSON-escaped; hex is authoritative for partial UTF-8. Mask hashes/counts are recorded, not full token masks or logits.')


def inspection_payload(record, vocabulary=None):
    """Expose original prompts/outputs and mask evidence, without timing comparisons."""
    raw = read(Path(record['source']))
    call_fields = ('phase', 'protocol', 'input_ids', 'input_text', 'output_ids', 'text',
                   'hole', 'finish_reason', 'conversation_messages', 'mask_metrics',
                   'sampled_ids', 'forced_spans', 'schema_appended_to_prompt', 'output_bytes_hex')
    return {**record, **{key: raw.get(key) for key in (
        'output', 'partial_output', 'prompt', 'validation_errors', 'error',
        'generated_tokens', 'sampled_tokens', 'inserted_tokens', 'mask_metrics',
        'generation_interface')},
        'messages': raw.get('generation', {}).get('messages', []),
        'calls': [{**{key: call[key] for key in call_fields if key in call},
                   'native_stream_trace': native_stream_trace(call, vocabulary)}
                  for call in raw.get('calls', [])]}


def write_report(report, out, new_root, history, tasks_path=TASKS):
    # Permit only the explicitly derived report child within a raw root.
    for raw_root in (new_root, history):
        if out.resolve().is_relative_to(raw_root.resolve()) and out.resolve() != (raw_root / 'report').resolve():
            raise ValueError('Inside raw roots only the report/ derived directory is writable')
    out.mkdir(parents=True, exist_ok=True)
    def write(path, value):
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
        temporary.replace(path)
    tasks = {t['id']: t for t in read(tasks_path)['tasks']}
    current = {r['task']: r for r in report['current_records']}
    vocabulary_path = new_root / 'vocabulary.json'
    vocabulary = read(vocabulary_path) if vocabulary_path.exists() else None
    historical = defaultdict(list)
    for record in report['historical_primary_records']:
        historical[record['task']].append(record)
    task_dir = out / 'tasks'
    task_dir.mkdir(exist_ok=True)
    for task_id in report['tasks']:
        task = tasks[task_id]
        if Path(task_id).name != task_id:
            raise ValueError('Task ID is not a safe filename')
        write(task_dir / f'{task_id}.json', dict(
            task=task_id, schema=task['schema'], input=task['input'], reference=task.get('reference'),
            schema_sha256=digest(task['schema']), input_sha256=digest(task['input']),
            records=([{**inspection_payload(current[task_id], vocabulary), 'cohort': 'current'}] if task_id in current else []) +
                    [{**inspection_payload(r), 'cohort': 'historical'} for r in historical[task_id]],
            comparisons=[r for r in report['comparisons'] if r['task'] == task_id],
            historical_sensitivity=[r for r in report['historical_sensitivity'] if r['task'] == task_id]))
    write(out / 'comparison.json', report)
    write(out / 'summary.json', {key: value for key, value in report.items()
                               if key not in ('current_records', 'historical_primary_records', 'historical_sensitivity')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_root', type=Path)
    parser.add_argument('--history', type=Path, default=HISTORY)
    parser.add_argument('--reviews', type=Path, default=REVIEWS,
                        help='Explicit source-adjudication profile; raw scores are retained')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.new_root, args.history, reviews_path=args.reviews)
    write_report(report, args.out, args.new_root, args.history)
    print(json.dumps({'current': report['current'], 'historical': report['historical']}, indent=2))


if __name__ == '__main__':
    main()
