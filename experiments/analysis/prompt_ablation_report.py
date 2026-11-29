"""Compare full/local hole prompts without counting missing trials or failures as wins."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from statistics import median
from experiments.analysis.warm_comparison_report import summarize
from implementation.schema_validation import validator_for


FILES = [('full', 'full-8192.json'), ('local', 'local-8192.json'),
         ('local-dedup', 'local-dedup-full-8192.json')]
SYSTEM = 'ours_local_masks'


def analyze(variants, manifest, expected=3):
    if expected < 2:
        raise ValueError('At least two repetitions required')
    tasks = [t for t in manifest['tasks'] if t.get('target_outcome', 'valid_task_completion') == 'valid_task_completion']
    schemas = {t['id']: t for t in tasks}
    indexed = {}
    output = []
    for label, raw in variants.items():
        rows = [r for r in raw['results'] if r['system'] == SYSTEM]
        summaries = {r['id']: r for r in summarize(dict(raw, results=rows), manifest)}
        by_task = {}
        for row in rows:
            task = schemas[row['id']]
            if row.get('schema_sha256') is not None and row['schema_sha256'] != task.get('schema_sha256'):
                raise ValueError('Schema hash mismatch: ' + row['id'])
            repetition = row.get('repetition', 0)
            if not 0 <= repetition < expected:
                raise ValueError('Unexpected repetition index')
            result = row['result']
            valid = result.get('status') == 'success' and validator_for(task['schema']).is_valid(result['value'])
            by_task.setdefault(row['id'], {})[repetition] = (row, valid)
        indexed[label] = by_task
        for task in tasks:
            measured = by_task.get(task['id'], {})
            summary = summaries.get(task['id'], {})
            warm = [measured[i][0] for i in range(1, expected)
                    if i in measured and measured[i][1]]
            # Suppress medians for incomplete or failed warm trials, avoiding
            # selection of only the fastest/successful subset of a configuration.
            warm_complete = len(warm) == expected - 1
            metric = lambda f: median(f(row) for row in warm) if warm_complete else None
            backend = lambda row: [t.get('backend', {}) for t in row.get('trace', [])]
            output.append(dict(task=task['id'], variant=label, expected=expected,
                observed=len(measured), valid=summary.get('valid', 0),
                invalid=sum(row['result'].get('status') == 'success' and not valid for row, valid in measured.values()),
                failed=sum(row['result'].get('status') != 'success' for row, _ in measured.values()),
                missing=expected-len(measured), warm_valid=len(warm), warm_expected=expected-1,
                warm_seconds=metric(lambda row: row['total_seconds']),
                input_tokens=metric(lambda row: sum(b.get('input_tokens', 0) for b in backend(row))),
                generated_tokens=metric(lambda row: row.get('generated_tokens', sum(b.get('output_tokens', 0) for b in backend(row)))),
                holes=metric(lambda row: len(row.get('trace', [])))))
    for result in output:
        pairs = []
        if result['variant'] != 'full':
            base = indexed.get('full', {}).get(result['task'], {})
            other = indexed[result['variant']].get(result['task'], {})
            pairs = [(base[i][0], other[i][0]) for i in base.keys() & other.keys() if base[i][1] and other[i][1]]
        result['paired_valid'] = len(pairs)
        result['changed_outputs'] = sum(a['result']['value'] != b['result']['value'] for a, b in pairs)
    return output


def render(rows, sources, configuration_differences=()):
    partial = any(row['missing'] for row in rows)
    lines = ['# Hole-prompt ablation', '', '**' + ('PARTIAL' if partial else 'COMPLETE') + '**: ' +
             f"{sum(r['observed'] for r in rows)}/{sum(r['expected'] for r in rows)} expected task/repetition measurements observed.", '',
             'Every success is independently schema-validated. Missing measurements remain unmeasured. Warm medians require all expected warm repetitions to be present and valid; otherwise they are withheld. Fixed greedy repetitions measure latency variation, not independent semantic accuracy.', '',
             'Changing prompt context can change choices, output length, and semantic quality. These are conformance/task-cost comparisons, not proven equivalent-work speedups. Changed outputs compare valid same-repetition pairs against full prompts.', '']
    for label, details in sources.items():
        lines.append(f"- {label}: `{details['file']}` (SHA256 `{details['sha256']}`)")
    if configuration_differences:
        lines += ['', '**Additional configuration differences:** ' + '; '.join(configuration_differences) + '. Do not attribute all differences to prompting.']
    lines += ['', '| Task | Prompt | Valid / expected | Invalid / failed / missing | Warm valid / expected | Warm median s | Input tokens | Generated tokens | Holes | Changed outputs / paired valid |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fmt = lambda x, digits=0: '—' if x is None else f'{x:.{digits}f}'
    order = {label: i for i, label in enumerate(sources)}
    task_order = {task: i for i, task in enumerate(dict.fromkeys(r['task'] for r in rows))}
    for row in sorted(rows, key=lambda r: (task_order[r['task']], order[r['variant']])):
        changed = '—' if row['variant'] == 'full' else f"{row['changed_outputs']}/{row['paired_valid']}"
        lines.append(f"| {row['task']} | {row['variant']} | {row['valid']}/{row['expected']} | {row['invalid']}/{row['failed']}/{row['missing']} | {row['warm_valid']}/{row['warm_expected']} | {fmt(row['warm_seconds'], 3)} | {fmt(row['input_tokens'], 1)} | {fmt(row['generated_tokens'], 1)} | {fmt(row['holes'], 1)} | {changed} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--expected-repetitions', type=int, default=3)
    args = parser.parse_args()
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes, parse_float=Decimal)
    variants, sources = {}, {}
    for label, filename in FILES:
        path = args.results_dir / filename
        if not path.exists():
            if label == 'local-dedup':
                continue
            # Required variants remain visible as wholly unmeasured.
            variants[label] = dict(results=[])
            sources[label] = dict(file=filename, sha256='not available')
            continue
        content = path.read_bytes()
        raw = json.loads(content, parse_float=Decimal)
        if raw.get('manifest_sha256') and raw['manifest_sha256'] != hashlib.sha256(manifest_bytes).hexdigest():
            raise ValueError('Manifest hash mismatch: ' + filename)
        if raw.get('repetitions', args.expected_repetitions) != args.expected_repetitions:
            raise ValueError('Configured repetition count mismatch: ' + filename)
        variants[label] = raw
        sources[label] = dict(file=filename, sha256=hashlib.sha256(content).hexdigest())
    baseline = variants['full']
    differences = []
    for label, raw in variants.items():
        if label == 'full' or not raw['results']:
            continue
        for key in ('model', 'revision', 'generation_limits', 'numeric_profile', 'temperature', 'reasoning',
                    'compiler_sha256', 'runtime_sha256', 'mask_server_sha256', 'schema_cache_mode', 'mask_cache_mode'):
            if baseline.get(key) != raw.get(key):
                differences.append(label + ': ' + key)
    rows = analyze(variants, manifest, args.expected_repetitions)
    output = args.results_dir / 'prompt-ablation.md'
    output.write_text(render(rows, sources, differences))
    print(output)


if __name__ == '__main__':
    main()
