"""Prepare a fully accounted plan and audit shared input rewrites before GPUs."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from jsonschema.validators import validator_for

from .structured_generation_protocol import (NORMALIZATION_VERSION, SOURCE, SPEC,
                                              digest, normalize, plan, tasks)


def prepare(dest):
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'schemas').mkdir(exist_ok=True)
    checked = []
    for task in tasks():
        raw = Path(task['schema_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != task['schema_sha256']:
            raise ValueError('Frozen schema bytes changed: '+task['task_id'])
        schema = json.loads(raw)
        normalized, edits = normalize(schema)
        examples = json.loads(Path(task['examples_path']).read_text())
        original_validator = validator_for(schema)(schema)
        normalized_validator = validator_for(normalized)(normalized)
        probes = [(True, v) for v in examples['valid']]
        probes += [(False, e['instance']) for e in examples['invalid']]
        probes += [(False, v) for v in [{}, [], None, '', 0, False]]
        for expected, value in probes:
            if original_validator.is_valid(value) != expected:
                raise ValueError('Oracle fixture mismatch: '+task['task_id'])
            if normalized_validator.is_valid(value) != expected:
                raise ValueError('Normalization changed oracle fixture: '+task['task_id'])
        (dest/'schemas'/(task['task_id']+'.json')).write_text(json.dumps(normalized, indent=2)+'\n')
        checked.append(dict(task_id=task['task_id'], original_sha256=hashlib.sha256(raw).hexdigest(),
                            normalized_sha256=digest(normalized), normalization_edits=edits,
                            oracle_cases=len(probes), passed=True))
    versions = {}
    for package in ['torch', 'transformers', 'xgrammar', 'llguidance', 'lmql', 'jsonschema']:
        versions[package] = importlib.metadata.version(package)
    report = dict(experiment='structured_generation_headroom', source=str(SOURCE), spec=str(SPEC),
                  normalization_version=NORMALIZATION_VERSION, versions=versions,
                  source_manifest_sha256=hashlib.sha256((SOURCE/'tasks.json').read_bytes()).hexdigest(),
                  schemas=checked, plans={phase:plan(phase) for phase in ['pilot', 'primary', 'warm']},
                  checks=dict(input_schema_count=len(checked)==24,
                              fixture_equivalence=all(x['passed'] for x in checked)),
                  passed=True, gpu_used=False,
                  limits='Fixture agreement does not prove complete schema or grammar equivalence; native backend probes are separate.')
    (dest/'preflight.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.output)
    print(json.dumps(dict(passed=report['passed'], schemas=len(report['schemas']),
                          oracle_cases=sum(t['oracle_cases'] for t in report['schemas']),
                          planned={p:len(v) for p,v in report['plans'].items()}, versions=report['versions'])))


if __name__ == '__main__':
    main()
