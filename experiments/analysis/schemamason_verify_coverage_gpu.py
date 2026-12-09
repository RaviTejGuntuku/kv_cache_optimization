"""Verify synced admission-v4 GPU coverage without conflating schema and semantics."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads((args.root / 'coverage-v4-inventory.json').read_text())
    for name, expected in inventory['files'].items():
        assert hashlib.sha256((args.root / name).read_bytes()).hexdigest() == expected, name
    rows = [json.loads(p.read_text()) for p in sorted((args.root / 'coverage-v4').rglob('evaluations/*.json'))]
    selected = json.loads(Path('experiments/specs/schemamason_final_validation/coverage-selection.json').read_text())['selected']
    assert len(rows) == 2 * len(selected)
    assert {r['task'] for r in rows} == set(selected)
    valid = [r for r in rows if r['status'] == 'valid_completion' and r.get('schema_valid') is True]

    def behavior(row):
        return [row.get('output'), [(c.get('input_ids'), c.get('output_ids'), c.get('mask_metrics')) for c in row.get('calls', [])]]

    regime_mismatches = []
    for task in selected:
        pair = {r['regime']: r for r in rows if r['task'] == task}
        assert set(pair) == {'compile_included', 'precompiled'}, task
        if behavior(pair['compile_included']) != behavior(pair['precompiled']):
            regime_mismatches.append(task)
    overlap = []
    overlap_mismatches = []
    for p in sorted((args.root / 'measured/rep-0/optimized/evaluations').glob('*.json')):
        baseline = json.loads(p.read_text())
        current = next(r for r in rows if (r['task'], r['regime']) == (baseline['task'], baseline['regime']))
        overlap.append((current['task'], current['regime']))
        if behavior(current) != behavior(baseline):
            overlap_mismatches.append(overlap[-1])
    report = dict(cells=len(rows), tasks=len(selected), verified_files=len(inventory['files']),
                  valid_completions=len(valid), failures=[dict(task=r['task'], regime=r['regime'], status=r['status']) for r in rows if r not in valid],
                  regime_mismatches=regime_mismatches, unchanged_admission_v3_overlap=len(overlap)-len(overlap_mismatches),
                  overlap_mismatches=overlap_mismatches,
                  semantic_accuracy='Not freshly rubric-scored. Exact output equality verifies unchanged behavior only where compared.')
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    assert len(valid) == len(rows) and not regime_mismatches and not overlap_mismatches


if __name__ == '__main__':
    main()
