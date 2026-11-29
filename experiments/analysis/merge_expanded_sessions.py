"""Join disjoint raw sessions without replacing outcomes or concealing restarts."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from experiments.analysis.expanded_comparison_report import analyze
from implementation.run_semantic_tasks import exact_json


def merge(paths, manifest):
    documents = [json.loads(p.read_bytes(), parse_float=Decimal) for p in paths]
    baseline = documents[0]
    # These vary across restarts; every other experiment setting must match.
    variable = {'results', 'mask_aot_seconds', 'device'}
    combined = {key: value for key, value in baseline.items() if key != 'results'}
    combined['results'] = []
    sessions = []
    for path, document in zip(paths, documents):
        for key in (baseline.keys() | document.keys()) - variable:
            if baseline.get(key) != document.get(key):
                raise ValueError(f'{path.name}: incompatible setting {key}')
        if document['device']['name'] != baseline['device']['name']:
            raise ValueError('Different GPU models require a separate comparison')
        session = path.stem
        sessions.append(dict(id=session, raw_file=path.name,
            raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            device=document['device'], mask_aot_seconds=document['mask_aot_seconds']))
        combined['results'].extend(dict(row, measurement_session=session)
                                   for row in document['results'])
    combined['measurement_sessions'] = sessions
    combined['timing_note'] = ('Single-pass measurements across restarted processes on the same GPU model. '
        'Each shard starts with fresh process-local caches. Not warm or uniformly cold timings.')
    # Independent validation also rejects duplicates, unknown cells and schema/hash mismatches.
    payload = (exact_json(combined) + '\n').encode()
    analyze(payload, manifest.read_bytes())
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() in [p.resolve() for p in args.inputs]:
        parser.error('Output must not overwrite a source session')
    payload = merge(args.inputs, args.manifest)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_bytes(payload)
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
