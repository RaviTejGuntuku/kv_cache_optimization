"""Aggregate the completed 72-schema comparison without timing failed outputs.

Run from repository root with PYTHONPATH=. after regenerating comparison-summary:
  PYTHONPATH=. .venv-structured-gen/bin/python experiments/results/20261126_expanded_gpu/analyze_complete.py
"""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from statistics import median
from implementation.run_semantic_tasks import exact_json


ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = Path(__file__).resolve().parent
OURS = 'ours_local_masks'
SYSTEMS = [OURS, 'plain', 'xgrammar', 'xgrammar_any_order', 'llguidance', 'jsonformer']
BUDGET_MARKERS = ('TOKEN_LIMIT', 'HOLE_LIMIT', 'CONTEXT_LIMIT', 'BYTE_LIMIT',
                  'OUTPUT_LIMIT', 'OUTPUT_BUDGET', 'INSUFFICIENT_BUDGET',
                  'NO_COMPLETION_WITHIN_LIMITS', 'ANSWER_OUTSIDE_LIMITS')
REJECTION_PREFIXES = ('UNSUPPORTED', 'CONSTRUCTION_UNAVAILABLE', 'INVALID_SCHEMA',
                      'UNSATISFIABLE', 'INVALID_REQUEST', 'INFEASIBLE')


def aggregate(report, manifest, raw):
    tasks = {task['id']: task for task in manifest['tasks']}
    if len(tasks) != 72 or len(manifest['tasks']) != 72:
        raise ValueError('Expected exactly 72 unique frozen tasks')
    expected = {(task, system) for task in tasks for system in SYSTEMS}
    if not report.get('complete') or report.get('completed_rows') != 432 or report.get('expected_rows') != 432:
        raise ValueError('Refusing incomplete report: all 432 final measurements are required')
    indexed = {}
    for row in report['rows']:
        key = row['id'], row['system']
        if key in indexed or row.get('repetition', 0) != 0:
            raise ValueError('Duplicate or repeated report row')
        if row['outcome'] not in ('valid', 'invalid', 'no_document'):
            raise ValueError('Report contains unmeasured outcomes')
        indexed[key] = row
    raw_keys = [(row['id'], row['system']) for row in raw['results']]
    if set(indexed) != expected or len(raw_keys) != 432 or set(raw_keys) != expected:
        raise ValueError('Incomplete or unexpected task/method grid')
    if raw.get('repetitions', 1) != 1 or any(row.get('repetition', 0) != 0 for row in raw['results']):
        raise ValueError('Expected single-pass measurements')
    strata = {}
    for field in ('benchmark', 'schema_origin', 'task_origin', 'selection_group'):
        groups = defaultdict(list)
        for identity, task in tasks.items():
            groups[str(task.get(field, 'unspecified'))].append(identity)
        strata[field] = {}
        for group, identities in groups.items():
            counts = {}
            for system in SYSTEMS:
                outcomes = Counter(indexed[identity, system]['outcome'] for identity in identities)
                counts[system] = dict(valid=outcomes['valid'], invalid=outcomes['invalid'],
                                      no_document=outcomes['no_document'], expected=len(identities))
            strata[field][group] = counts
    comparisons = []
    for system in SYSTEMS[1:]:
        paired = []
        for identity in tasks:
            ours, other = indexed[identity, OURS], indexed[identity, system]
            if ours['outcome'] != 'valid' or other['outcome'] != 'valid':
                continue
            left, right = ours['seconds'], other['seconds']
            if left is None or right is None or left <= 0 or right <= 0:
                raise ValueError('Mutually valid task lacks positive measured times')
            paired.append(dict(id=identity, ours_seconds=left, baseline_seconds=right,
                               baseline_over_ours=right / left))
        our_sum = sum((p['ours_seconds'] for p in paired), Decimal(0))
        other_sum = sum((p['baseline_seconds'] for p in paired), Decimal(0))
        comparisons.append(dict(baseline=system, mutually_valid=len(paired),
            ours_faster=sum(p['ours_seconds'] < p['baseline_seconds'] for p in paired),
            ours_slower=sum(p['ours_seconds'] > p['baseline_seconds'] for p in paired),
            ties=sum(p['ours_seconds'] == p['baseline_seconds'] for p in paired),
            ours_sum_seconds=our_sum, baseline_sum_seconds=other_sum,
            ratio_of_sums=other_sum / our_sum if paired else None,
            median_per_task_ratio=median(p['baseline_over_ours'] for p in paired) if paired else None,
            pairs=paired))
    failure = lambda row: {key: row.get(key) for key in
                          ('id', 'system', 'outcome', 'original_code', 'reason', 'error_message', 'seconds', 'validation_errors')}
    failures = [row for row in report['rows'] if row['outcome'] != 'valid']
    budget = [failure(row) for row in failures if any(marker in
              (str(row.get('reason', '')) + ' ' + str(row.get('error_message', ''))).upper()
              for marker in BUDGET_MARKERS)]
    ours_failures = [row for row in failures if row['system'] == OURS]
    return dict(scope='Completed selected development set; first-pass request times, not warm latency. '
                      'One greedy sample per task/method provides no statistical confidence interval. '
                      'Mutually valid outputs need not have equivalent semantic quality, content, length, or token work. '
                      'No failed/rejected/invalid output timing enters speed comparisons.',
        tasks=72, measurements=432, systems=SYSTEMS, metadata=report.get('metadata', {}),
        strata=strata, comparisons=comparisons,
        ratio_definition='baseline time / our time; >1 means ours faster. Ratio of sums weights by elapsed work; median ratios weight tasks equally. Ties require exact measured equality.',
        budget_failure_detection=list(BUDGET_MARKERS), budget_failures=budget,
        ours_rejections=[failure(row) for row in ours_failures if row['outcome'] == 'no_document'
                         and str(row.get('original_code', '')).startswith(REJECTION_PREFIXES)],
        ours_no_document=[failure(row) for row in ours_failures if row['outcome'] == 'no_document'],
        ours_invalid_successes=[dict(failure(row), value=row.get('value')) for row in ours_failures if row['outcome'] == 'invalid'])


def render(result):
    lines = ['# Completed expanded comparison', '', result['scope'], '',
             'All 432 measurements are present. Validity below means schema conformance; each cell is valid / total tasks.', '']
    for field, groups in result['strata'].items():
        lines += ['## ' + field.replace('_', ' '), '',
                  '| Stratum | ' + ' | '.join(SYSTEMS) + ' |', '|---|' + '---:|' * len(SYSTEMS)]
        for name, systems in groups.items():
            lines.append('| ' + name + ' | ' + ' | '.join(f"{systems[s]['valid']}/{systems[s]['expected']}" for s in SYSTEMS) + ' |')
        lines.append('')
    lines += ['## Timing on mutually valid tasks only', '', result['ratio_definition'], '',
              '| Baseline | Paired tasks | Ours faster / slower / ties | Ours total s | Baseline total s | Ratio of sums | Median task ratio |',
              '|---|---:|---:|---:|---:|---:|---:|']
    fmt = lambda value: '—' if value is None else f'{value:.3f}'
    for pair in result['comparisons']:
        lines.append(f"| {pair['baseline']} | {pair['mutually_valid']} | {pair['ours_faster']}/{pair['ours_slower']}/{pair['ties']} | {fmt(pair['ours_sum_seconds'])} | {fmt(pair['baseline_sum_seconds'])} | {fmt(pair['ratio_of_sums'])} | {fmt(pair['median_per_task_ratio'])} |")
    for label, key in [('Budget failures', 'budget_failures'), ('Our compiler rejections', 'ours_rejections'),
                       ('Our invalid successes', 'ours_invalid_successes')]:
        lines += ['', '## ' + label, '']
        if not result[key]:
            lines.append('None observed.')
        else:
            for failure in result[key]:
                reason = failure.get('error_message') or failure.get('reason')
                lines.append(f"- {failure['id']} / {failure['system']}: {str(reason).replace(chr(10), ' ')}")
    lines += ['', 'Full JSON retains all per-task timing pairs, no-document outcomes, and source hashes. Budget failure classification uses the explicit error-code markers listed in JSON; it does not infer nontermination from latency.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=DIRECTORY / 'comparison-summary.json')
    parser.add_argument('--raw', type=Path, default=DIRECTORY / 'full-8192.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'experiments/specs/expanded_comparison/tasks.json')
    args = parser.parse_args()
    summary_bytes, raw_bytes, manifest_bytes = args.summary.read_bytes(), args.raw.read_bytes(), args.manifest.read_bytes()
    report, raw, manifest = [json.loads(content, parse_float=Decimal) for content in (summary_bytes, raw_bytes, manifest_bytes)]
    raw_hash, manifest_hash = hashlib.sha256(raw_bytes).hexdigest(), hashlib.sha256(manifest_bytes).hexdigest()
    if report['raw_sha256'] != raw_hash or report['manifest_sha256'] != manifest_hash or raw.get('manifest_sha256') != manifest_hash:
        raise ValueError('Raw/manifest/report hash mismatch; regenerate the independent report after final sync')
    result = aggregate(report, manifest, raw)
    result.update(raw_sha256=raw_hash, manifest_sha256=manifest_hash,
                  summary_sha256=hashlib.sha256(summary_bytes).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (DIRECTORY / 'aggregate.json').write_text(exact_json(result) + '\n')
    (DIRECTORY / 'aggregate.md').write_text(render(result))
    print('Aggregated432complete measurements; failure timings excluded from pairwise comparisons')


if __name__ == '__main__':
    main()
