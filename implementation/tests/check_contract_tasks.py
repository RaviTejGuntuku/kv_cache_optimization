"""Verify frozen benchmark tasks and report compiler readiness without masking gaps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from jsonschema import validators, Draft202012Validator
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'docs/benchmark_contract_tasks/tasks.json'

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def verify(manifest):
    assert len(manifest['tasks']) == 24
    assert sum(t['tier'] == 'stress' for t in manifest['tasks']) == 21
    count = 0
    for task in manifest['tasks']:
        raw = task['upstream_record']
        assert digest(raw) == task['upstream_record_sha256']
        schema = raw['schema']
        if isinstance(schema, str): schema = json.loads(schema)
        assert schema == task['schema']
        assert digest(schema) == task['schema_sha256']
        assert task['input']['prompt_or_description'] == raw.get('description', raw.get('prompt'))
        if task['target_outcome'] == 'valid_task_completion':
            cls = validators.validator_for(schema, default=Draft202012Validator)
            cls.check_schema(schema)
            oracle = cls(schema)
            assert oracle.is_valid(task['reference'])
            assert any(not p['expected_valid'] for p in task['probes'])
            for probe in task['probes']:
                assert oracle.is_valid(probe['instance']) == probe['expected_valid'], (task['id'], probe['label'])
                count += 1
    return count

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    probes = verify(manifest)
    compiler = Path(os.environ.get("SCHEMA_COMPILER", str(ROOT / 'implementation/_build/default/compiler/compile.exe')))
    results = []
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / 'schema.json'
        for task in manifest['tasks']:
            source.write_text(json.dumps(task['schema']))
            process = subprocess.run([str(compiler), str(source), '8192'], capture_output=True, text=True)
            response = json.loads(process.stdout)
            code = response.get('code')
            status = ('compiled_not_task_tested' if response['status'] == 'compiled'
                      else 'not_implemented' if code == 'CONSTRUCTION_UNAVAILABLE'
                      else 'expected_rejection_pass' if code == task['target_outcome']
                      else 'unexpected_rejection')
            results.append({'id': task['id'], 'benchmark': task['benchmark'], 'upstream_id': task['upstream_id'],
                            'target_outcome': task['target_outcome'], 'compiler_status': status,
                            'compiler_result': response, 'live_model_status': 'not_run'})
    report = {'suite': manifest['version'], 'schema_and_task_integrity_checked': 24,
              'instance_probes_checked': probes, 'compiler_max_output_bytes': 8192,
              'note': 'Compiler readiness only; no end-to-end or model-quality success claimed.',
              'compiler_sha256': hashlib.sha256(compiler.read_bytes()).hexdigest(), 'tasks': results}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'24 original tasks verified; {probes} instance probes checked.')
    for status in sorted({r['compiler_status'] for r in results}):
        print(status, sum(r['compiler_status'] == status for r in results))

if __name__ == '__main__':
    main()
