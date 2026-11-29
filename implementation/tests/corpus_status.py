"""Report compiler coverage honestly; acceptance alone is not a generation pass."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--numeric-profile', type=json.loads, help='Explicit decimal representation limits; omitted means no profile')
    args = parser.parse_args()
    compiler = Path(os.environ.get("SCHEMA_COMPILER", str(ROOT / 'implementation/_build/default/compiler/compile.exe')))
    manifest = json.loads((ROOT / 'docs/development_suite/manifest.json').read_text())
    results = []
    with tempfile.TemporaryDirectory() as directory:
        schema_path = Path(directory) / 'schema.json'
        for case in manifest['cases']:
            encoded = json.dumps(case['schema'], sort_keys=True)
            assert hashlib.sha256(encoded.encode()).hexdigest() == case['source_schema_sha256']
            schema_path.write_text(encoded)
            command = [str(compiler), str(schema_path), '8192']
            if args.numeric_profile is not None:command.append(json.dumps(args.numeric_profile))
            run = subprocess.run(command, capture_output=True, text=True)
            try:
                result = json.loads(run.stdout)
            except ValueError:
                result = {'status': 'error', 'code': 'PROCESS_FAILURE', 'message': run.stderr}
            expected = case['expected_target_outcome']
            code = result.get('code')
            status = ('compiled_not_generation_tested' if result['status'] == 'compiled'
                      else 'not_implemented' if code == 'CONSTRUCTION_UNAVAILABLE'
                      else 'expected_rejection_pass' if code == expected
                      else 'unexpected_rejection')
            results.append({'case_id': case['case_id'], 'source_id': case['source_id'],
                            'expected': expected, 'status': status, 'compiler_result': result})
    report = {'suite': manifest['version'], 'scope': 'Compiler status only, no model or generation benchmark',
              'numeric_profile': args.numeric_profile,
              'max_output_bytes': 8192, 'cost_model': 'compact-utf8-json-bytes-v1',
              'compiler_sha256': hashlib.sha256(compiler.read_bytes()).hexdigest(),
              'cases': results}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    for status in sorted({r['status'] for r in results}):
        print(status, sum(r['status'] == status for r in results))

if __name__ == '__main__':
    main()
