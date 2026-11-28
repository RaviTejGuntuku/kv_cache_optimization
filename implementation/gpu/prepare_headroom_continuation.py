"""Record an explicit current-code cohort of ONLY never-started primary cells.

CPU-only preparation; does not provision hardware, invoke models, or change any
existing ledger record. Use the same output root as the restored original ledger.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from implementation.headroom_replay import (
    MODEL_REGISTRY, attempt_state, load_inputs, plan, write_immutable,
)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cohort', required=True)
    parser.add_argument('--compiler', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--source-commit', default=os.environ.get('SCHEMA_SOURCE_COMMIT'),
                        help='Deployment commit when the remote checkout omits .git')
    args = parser.parse_args()
    if Path(args.cohort).name != args.cohort or args.cohort in ('.', '..'):
        raise ValueError('Cohort must be a single directory name')
    for folder in ('started', 'attempts'):
        if not (args.output / folder).is_dir():
            raise ValueError('Restore the original immutable ledger first: ' + folder)
    existing = sorted((args.output / 'started').glob('*.json'))
    existing += sorted((args.output / 'attempts').glob('*.json'))
    if not existing:
        raise ValueError('Refusing continuation with an empty original ledger')
    _, manifest, _, inputs = load_inputs()
    model_rows = []
    for gpu, (model, revision) in enumerate(MODEL_REGISTRY):
        cells = plan(manifest, model, inputs, phase='primary')
        states = {c['attempt_id']: attempt_state(args.output, c) for c in cells}
        model_rows.append(dict(gpu=gpu, model=model, revision=revision,
            pending_attempt_ids=[c['attempt_id'] for c in cells if states[c['attempt_id']] == 'pending'],
            completed=sum(s == 'completed' for s in states.values()),
            interrupted_started=sum(s == 'interrupted_unmeasured' for s in states.values())))
    sources = list(Path('implementation/compiler').glob('*.ml'))
    sources += list(Path('implementation/compiler').glob('*.mli'))
    sources += list(Path('implementation/runtime').rglob('*.cpp'))
    sources += list(Path('implementation/runtime').rglob('*.hpp'))
    sources += list(Path('implementation').glob('*.py'))
    sources += list(Path('implementation/gpu').glob('*headroom*'))
    binary_paths = dict(compiler=args.compiler.resolve(), runtime=args.runtime.resolve(),
                        mask_server=args.runtime.resolve().with_name('mask-server'))
    result = dict(scope='Remaining never-started primary attempts using current patched code; separate binary/code cohort, not a rerun',
        cohort=args.cohort, **inputs,
        source_commit=args.source_commit or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(p): file_hash(p) for p in sorted(set(sources)) if p.is_file()},
        binary_sha256={name: file_hash(p) for name, p in binary_paths.items()},
        binary_paths={name: str(p) for name, p in binary_paths.items()},
        preexisting_ledger_sha256={str(p.relative_to(args.output)): file_hash(p) for p in existing},
        models=model_rows,
        no_retries=True, phase='primary')
    path = args.output / 'continuations' / args.cohort / 'cohort.json'
    write_immutable(path, result)
    print(json.dumps(dict(cohort_file=str(path), models=model_rows), indent=2))


if __name__ == '__main__':
    main()
