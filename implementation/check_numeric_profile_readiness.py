"""Measure original-suite compilation against one frozen compiler executable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks', nargs='*')
    parser.add_argument('--profile', default='{"significant_digits":16,"min_order":-12,"max_order":12}')
    parser.add_argument('--timeout', type=float, default=120)
    args = parser.parse_args()
    profile = json.loads(args.profile)
    manifest = Path('docs/benchmark_contract_tasks/tasks.json')
    compiler = Path(os.environ.get("SCHEMA_COMPILER", str(Path('implementation/_build/default/compiler/compile.exe'))))
    report = dict(scope='Compiler readiness within explicit numeric limits; not model quality',
                  numeric_profile=profile, measurement_timeout_seconds=args.timeout,
                  source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), tasks=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        frozen = Path(directory)/'compiler'
        shutil.copy2(compiler, frozen)
        report['compiler_sha256'] = hashlib.sha256(frozen.read_bytes()).hexdigest()
        source = Path(directory)/'schema.json'
        for task in json.loads(manifest.read_text())['tasks']:
            if args.tasks and task['id'] not in args.tasks:
                continue
            source.write_text(json.dumps(task['schema']))
            start = time.monotonic()
            row = dict(id=task['id'], schema_sha256=task['schema_sha256'], target=task['target_outcome'])
            try:
                run = subprocess.run([str(frozen),str(source),'8192',json.dumps(profile)],
                                     capture_output=True,text=True,timeout=args.timeout)
                result = json.loads(run.stdout)
                artifact = result.pop('artifact',None)
                row.update(result=result,exit_code=run.returncode)
                if artifact:
                    row['artifact_bytes'] = len(run.stdout.encode())
                    row['artifact_sha256'] = hashlib.sha256(json.dumps(artifact,sort_keys=True).encode()).hexdigest()
            except subprocess.TimeoutExpired:
                row['result'] = dict(status='pilot_timeout',note='Measurement limit; no satisfiability conclusion')
            except json.JSONDecodeError:
                row['result'] = dict(status='process_failure',exit_code=run.returncode,stderr=run.stderr[-2000:])
            row['seconds'] = time.monotonic()-start
            report['tasks'].append(row)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(row),flush=True)


if __name__ == '__main__':
    main()
