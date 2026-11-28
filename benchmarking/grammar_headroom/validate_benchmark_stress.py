"""Verify frozen benchmark schemas, witnesses, negative examples, and source hashes."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

from jsonschema.validators import validator_for

from benchmarking.grammar_headroom.schema_complexity import measure
from benchmarking.grammar_headroom.schema_required_depth import required_depth


def validate(root):
    rows = json.loads((root / 'tasks.json').read_text())
    config_path=root/'study.json'
    config=json.loads(config_path.read_text()) if config_path.exists() else dict(expected_tasks=3,minimum_required_depth_estimate=5)
    assert len(rows) == config['expected_tasks']
    assert len({row['task_id'] for row in rows}) == len(rows)
    assert all(row['required_depth_estimate'] >= config['minimum_required_depth_estimate'] for row in rows)
    counts = collections.Counter()
    for row in rows:
        path = Path(row['schema_path'])
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row['schema_sha256'], path
        schema = json.loads(raw)
        cls = validator_for(schema)
        cls.check_schema(schema)
        validator = cls(schema)  # format annotations are not assertions in this study.
        assert measure(schema) == row['metrics'], path
        assert required_depth(schema) == row['required_depth_estimate'], path
        assert all(not validator.is_valid(x) for x in [{}, [], None, '', 0, False]), path
        examples = json.loads(Path(row['examples_path']).read_text())
        for instance in examples['valid']:
            validator.validate(instance)
            counts['valid_examples'] += 1
        for example in examples['invalid']:
            errors = list(validator.iter_errors(example['instance']))
            assert errors, path
            assert errors[0].validator == example['validator'], path
            assert list(errors[0].schema_path) == example['schema_path'], path
            counts['invalid_examples'] += 1
        counts[row['source']] += 1
        counts[row['tier']] += 1
    return dict(tasks=len(rows), **counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('SCHEMA_STRESS_SPEC','experiments/specs/20261108__benchmark_schema_stress')))
    args = parser.parse_args()
    print(json.dumps(validate(args.root), indent=2))
