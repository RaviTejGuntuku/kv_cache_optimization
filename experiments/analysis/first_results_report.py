"""Render independently revalidated, locally synced GPU checkpoint results."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
from implementation.analyze_comparison import analyze
from implementation.schema_validation import validator_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analysis = analyze(args.raw, args.manifest)
    raw = json.loads(args.raw.read_text(), parse_float=Decimal)
    manifest = json.loads(args.manifest.read_text(), parse_float=Decimal)
    tasks = {task['id']: task for task in manifest['tasks']}
    systems = list(dict.fromkeys(row['system'] for row in raw['results']))
    cells = {}
    failures = []
    for row in raw['results']:
        identity = row['id'], row['system']
        if row.get('schema_valid') is True:
            cells[identity] = 'Valid'
        elif row.get('schema_valid') is False:
            errors = list(validator_for(tasks[row['id']]['schema']).iter_errors(row['result']['value']))
            assertions = sorted({str(error.validator) for error in errors})
            cells[identity] = 'Invalid: ' + ', '.join(assertions)
            failures.append(dict(id=row['id'], system=row['system'], errors=[
                dict(path=list(error.absolute_path), schema_path=list(error.absolute_schema_path),
                     assertion=error.validator, message=error.message) for error in errors]))
        else:
            message = row['result'].get('code', row['result'].get('message', 'Unknown failure'))
            if 'oneOf constraints are not supported' in message:
                message = 'oneOf rejected'
            cells[identity] = 'No document: ' + message.replace('|', '/').replace('\n', ' ')[:100]
    lines = ['# GPU development comparison', '',
             f"Model: {raw['model']}; generated-token budget per document: {raw['max_generated_tokens']}.",
             f"Baseline brevity prompt ablation: {raw.get('baseline_brevity', False)}.",
             'One greedy run, reasoning off, no retries. Selected development tasks; not representative benchmark coverage.',
             'Our adapter also limits each hole to 256 generated tokens and each document to 128 holes / 8,192 bytes. '
             'Deterministic emitted bytes are not model-generated tokens. Semantic quality is not established by this table.', '',
             '| System | Valid | Invalid | No document | Unmeasured |',
             '|---|---:|---:|---:|---:|']
    for system in systems:
        counts = analysis['conformance'][system]
        lines.append(f"| {system} | {counts['valid_completions']} | {counts['invalid_outputs']} | {counts['no_document']} | {len(counts['unmeasured_generation'])} |")
    lines += ['', '| Task | ' + ' | '.join(systems) + ' |', '|---|' + '---|' * len(systems)]
    for task in manifest['tasks']:
        lines.append('| ' + task['id'] + ' | ' + ' | '.join(cells.get((task['id'], system), 'Not measured') for system in systems) + ' |')
    lines += ['', 'Validation-error details and independent analysis accompany this table. '
              'Raw source/binary hashes and package versions identify the exact implementation. '
              'Serial timings include cold setup and do not establish serving throughput.', '']
    lines += ['## Our serial-path cost diagnostics', '',
              'Mask preparation is currently lazy and included in total time; these are not warm serving measurements.', '',
              '| Task | Holes | Summed input tokens | Generated tokens | Mask preparation (s) | Total (s) |',
              '|---|---:|---:|---:|---:|---:|']
    for row in raw['results']:
        if row['system'] != 'ours_local_masks':
            continue
        backend = [entry.get('backend', {}) for entry in row.get('trace', [])]
        inputs = sum(entry.get('input_tokens', 0) for entry in backend)
        prepare = sum(entry.get('mask_prepare_seconds', 0) for entry in backend)
        lines.append(f"| {row['id']} | {len(backend)} | {inputs} | {row.get('generated_tokens')} | {prepare:.2f} | {row['total_seconds']:.2f} |")
    args.output.write_text('\n'.join(lines) + '\n')
    args.output.with_suffix('.validation.json').write_text(json.dumps(failures, indent=2) + '\n')
    args.output.with_suffix('.analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')
    print(f"Revalidated and rendered {len(raw['results'])} completed rows")


if __name__ == '__main__':
    main()
