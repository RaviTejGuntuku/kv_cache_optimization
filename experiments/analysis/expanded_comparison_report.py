"""Validate a six-method, single-pass comparison against its full frozen manifest."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from implementation.run_semantic_tasks import exact_json
from implementation.schema_validation import validator_for


SYSTEMS = ['ours_local_masks', 'plain', 'xgrammar', 'xgrammar_any_order', 'llguidance', 'jsonformer']
OUTCOMES = ['valid', 'invalid', 'no_document', 'incomplete', 'missing']


def failure_kind(source, entry):
    if entry['outcome'] != 'no_document':
        return entry['outcome']
    result = source.get('result') or {}
    reason = str(result.get('code') or result.get('message') or '')
    if reason == 'TOKEN_LIMIT_EXCEEDED': return 'token_limit'
    if reason == 'HOLE_LIMIT_EXCEEDED': return 'hole_limit'
    if source['system'] == 'ours_local_masks' and reason.startswith('UNSUPPORTED_'):
        return 'compile_rejection'
    if source['system'] == 'llguidance' and (
            reason.startswith('Unimplemented keys:') or reason.startswith('oneOf constraints are not supported.')):
        return 'compile_rejection'
    if source['system'].startswith('xgrammar') and 'Integer exceeds maximum limit' in reason:
        return 'compile_error'
    if source['system'] == 'jsonformer':
        if reason.startswith('Unsupported schema type:'): return 'runtime_unsupported_type'
        if reason in ("'type'", "'properties'"): return 'runtime_schema_access_error'
    return 'other_error'


def analyze(raw_bytes, manifest_bytes):
    raw = json.loads(raw_bytes, parse_float=Decimal)
    manifest = json.loads(manifest_bytes, parse_float=Decimal)
    hash_manifest = json.loads(manifest_bytes)
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if raw.get('manifest_sha256') != manifest_hash:
        raise ValueError('Manifest hash mismatch')
    if raw.get('repetitions', 1) != 1:
        raise ValueError('This report requires one repetition per task/method')
    tasks = {}
    for task, hash_task in zip(manifest['tasks'], hash_manifest['tasks']):
        if task['id'] in tasks:
            raise ValueError('Duplicate manifest task')
        actual_hash = hashlib.sha256(json.dumps(hash_task['schema'], sort_keys=True).encode()).hexdigest()
        if task['schema_sha256'] != actual_hash:
            raise ValueError('Manifest schema hash mismatch: ' + task['id'])
        tasks[task['id']] = task
    observed = {}
    for row in raw['results']:
        identity = row['id'], row['system']
        if row['id'] not in tasks or row['system'] not in SYSTEMS:
            raise ValueError('Unknown task/method')
        if row.get('repetition', 0) != 0:
            raise ValueError('Unexpected repetition')
        if identity in observed:
            raise ValueError('Duplicate task/method/repetition')
        if row.get('schema_sha256') != tasks[row['id']]['schema_sha256']:
            raise ValueError('Raw schema hash mismatch: ' + row['id'])
        observed[identity] = row
    rows = []
    for identity, task in tasks.items():
        validator = validator_for(task['schema'])
        for system in SYSTEMS:
            source = observed.get((identity, system))
            entry = dict(id=identity, system=system, repetition=0, schema_sha256=task['schema_sha256'],
                         outcome='missing', seconds=None, reason='Not measured', validation_errors=[])
            if source is not None:
                if 'measurement_session' in source:
                    entry['measurement_session'] = source['measurement_session']
                result = source.get('result') or {}
                status = result.get('status')
                entry.update(original_status=status, original_code=result.get('code'),
                             seconds=source.get('total_seconds'), reason='',
                             generated_tokens=source.get('generated_tokens', source.get('metadata', {}).get('output_tokens')))
                if status in (None, 'pending', 'running', 'incomplete'):
                    entry.update(outcome='incomplete', reason='Measurement has no final result')
                elif status == 'success':
                    if 'value' not in result:
                        raise ValueError('Success missing output value: ' + identity)
                    errors = list(validator.iter_errors(result['value']))
                    entry.update(outcome='invalid' if errors else 'valid', value=result['value'],
                        validation_errors=[dict(keyword=e.validator, path=list(e.absolute_path),
                            schema_path=list(e.absolute_schema_path), message=e.message) for e in errors])
                    if errors:
                        entry['reason'] = ', '.join(sorted({str(e.validator) for e in errors}))
                    claimed = source.get('schema_valid')
                    if claimed is not None and claimed != (not errors):
                        entry['raw_validation_disagrees'] = True
                else:
                    # A compile rejection—even an expected one—is not a valid document.
                    entry.update(outcome='no_document', reason=str(result.get('code') or result.get('message') or status))
                    if result.get('message'):
                        entry['error_message'] = result['message']
                if 'partial_wire' in source:
                    entry['partial_wire'] = source['partial_wire']
                entry['failure_kind'] = failure_kind(source, entry)
                if source['system'] == 'jsonformer' and entry['outcome'] == 'no_document':
                    entry['model_work_before_error'] = bool(source.get('metadata', {}).get('output_tokens', 0))
            else:
                entry['failure_kind'] = 'missing'
            rows.append(entry)
    summary = {}
    for system in SYSTEMS:
        counts = Counter(row['outcome'] for row in rows if row['system'] == system)
        summary[system] = dict(expected=len(tasks), **{outcome: counts[outcome] for outcome in OUTCOMES})
        summary[system]['failure_kinds'] = dict(Counter(row['failure_kind'] for row in rows if row['system'] == system))
    completed = sum(row['outcome'] not in ('missing', 'incomplete') for row in rows)
    metadata = {key: raw.get(key) for key in (
        'model', 'revision', 'device', 'versions', 'generation_limits', 'max_generated_tokens',
        'conformance_context', 'baseline_brevity', 'completion_policy', 'reasoning', 'temperature',
        'numeric_profile', 'schema_cache_mode', 'mask_cache_mode', 'baseline_cache_mode',
        'compiler_sha256', 'runtime_sha256', 'mask_server_sha256', 'source_sha256',
        'measurement_sessions', 'timing_note')}
    return dict(version='expanded-comparison-report-v1', manifest_sha256=manifest_hash,
                raw_sha256=hashlib.sha256(raw_bytes).hexdigest(), complete=completed == len(rows),
                expected_rows=len(rows), observed_rows=len(observed), completed_rows=completed,
                expected_repetitions=1, systems=SYSTEMS, metadata=metadata, summary=summary, rows=rows,
                scope='Single-pass selected-task comparison, not warm latency or representative population coverage. '
                      'Valid means independently schema-conforming output, not semantic correctness. '
                      'Compilation rejections/errors are not valid completions; missing/incomplete rows are unmeasured.')


def markdown(report):
    lines = ['# Expanded single-pass comparison', '',
             f"**{'COMPLETE' if report['complete'] else 'PARTIAL'}:** {report['completed_rows']}/{report['expected_rows']} final measurements; {report['observed_rows']} rows observed.", '',
             report['scope'], '',
             'Times are request wall-clock seconds, including errors/rejections where measured. A fast failure is not a speedup. Single first-pass measurements can reuse process/model/domain state from preceding tasks; they are not uniformly cold or warm.', '',
             '| Method | Valid | Invalid | No document | Incomplete | Missing | Expected |',
             '|---|---:|---:|---:|---:|---:|---:|']
    if report['metadata'].get('timing_note'):
        lines[7:7] = [report['metadata']['timing_note'], '']
    for system in SYSTEMS:
        count = report['summary'][system]
        lines.append('| ' + system + ' | ' + ' | '.join(str(count[k]) for k in OUTCOMES + ['expected']) + ' |')
    lines += ['', '## Failure stages (not interchangeable)', '',
              '| Method | Compiler rejection | Compiler error | Token limit | Hole limit | Runtime unsupported type | Runtime schema-access error | Other error |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    kinds = ['compile_rejection', 'compile_error', 'token_limit', 'hole_limit',
             'runtime_unsupported_type', 'runtime_schema_access_error', 'other_error']
    for system in SYSTEMS:
        counts = report['summary'][system]['failure_kinds']
        lines.append('| ' + system + ' | ' + ' | '.join(str(counts.get(k, 0)) for k in kinds) + ' |')
    lines += ['', 'JSONformer does not have a separate ahead-of-time compiler here. Its schema-handling errors can occur before or after model work; per-row metadata distinguishes these.', '',
              '| Task | ' + ' | '.join(SYSTEMS) + ' |', '|---|' + '---|' * len(SYSTEMS)]
    grouped = defaultdict(dict)
    errors = defaultdict(list)
    for row in report['rows']:
        seconds = '' if row['seconds'] is None else f" {row['seconds']:.3f}s"
        grouped[row['id']][row['system']] = row['outcome'] + seconds
        if row['outcome'] in ('invalid', 'no_document'):
            errors[(row['system'], row['reason'])].append(row['id'])
    for identity, cells in grouped.items():
        lines.append('| ' + identity + ' | ' + ' | '.join(cells[s] for s in SYSTEMS) + ' |')
    lines += ['', '## Observed failure reasons', '', '| Method | Reason | Tasks |', '|---|---|---|']
    escape = lambda value: value.replace('|', '\\|').replace('\n', ' ')
    for (system, reason), identities in errors.items():
        lines.append(f"| {system} | {escape(reason)[:200]} | {', '.join(identities)} |")
    lines += ['', f"Manifest SHA256: `{report['manifest_sha256']}`", f"Raw SHA256: `{report['raw_sha256']}`", '',
              'JSON includes complete errors, validation paths, outputs, and source/binary/run metadata. JSONformer retains its native item/value limits and internal numeric retries; do not interpret the shared document-token cap as identical internal generation policies.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='JSON output; Markdown uses the same stem')
    args = parser.parse_args()
    report = analyze(args.raw.read_bytes(), args.manifest.read_bytes())
    report.update(raw_path=str(args.raw), manifest_path=str(args.manifest),
        reporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(exact_json(report) + '\n')
    args.output.with_suffix('.md').write_text(markdown(report))
    print(f"{report['completed_rows']}/{report['expected_rows']} final measurements; complete={report['complete']}")


if __name__ == '__main__':
    main()
