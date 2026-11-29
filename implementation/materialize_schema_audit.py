"""Recover exact active-corpus schemas independently of compiler outcomes.

Every recovered schema must match the frozen support-inventory hash. Missing
sources remain explicit exclusions; no dialect rewriting or invented schemas.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def digest(schema):
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def decoded(value):
    while isinstance(value, str):
        value = json.loads(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'experiments/specs/schema_preserving_corpus')
    parser.add_argument('--mdonigian', type=Path, default=Path('/tmp/paper-task-additions/mdonigian.jsonl'))
    args = parser.parse_args()
    profile_path = ROOT/'docs/draft202012_support_profile.json'
    inventory = json.loads(profile_path.read_text())['rows']
    locators = {(r['benchmark'], r['id'], r['schema_sha256']): r
                for r in csv.DictReader((ROOT/'docs/composition_patterns.csv').open())}
    # Build a content-addressed recovery index from all pinned, cached parquet
    # sources. Benchson reuses original schemas; identical hashes are sufficient
    # for schema-only compilation even if its separate prompt cache is absent.
    recovered = {}
    for source in sorted({r['source'] for r in locators.values()
                          if r['benchmark'] == 'JSONSchemaBench-test'}):
        path = Path(source)
        if not path.exists():
            continue
        for row in pq.read_table(path).to_pylist():
            schema = decoded(row['json_schema'])
            recovered.setdefault(digest(schema), (schema, str(path), str(row['unique_id'])))
    jsonl_cache = {}
    rows, missing = [], []
    for row in inventory:
        identity = row['benchmark'], row['id'], row['schema_sha256']
        meta = locators[identity]
        original = meta['source']
        path = Path(original)
        schema = None
        resolved = None
        recovery = 'original_source'
        if row['benchmark'] == 'JSONSchemaBench-test' or (row['benchmark'] == 'benchson' and not path.exists()):
            match = recovered.get(row['schema_sha256'])
            if match:
                schema, resolved, recovered_id = match
                recovery = 'exact_schema_hash_in_pinned_parquet'
        elif row['benchmark'] == 'SchemaBench-Complex-subset':
            path = ROOT/'experiments/data/schema-benchmark-selection-cache/schemabench'/f'{original}.json'
            if path.exists():
                schema = json.loads(path.read_text())
                resolved = str(path)
        elif row['benchmark'] == 'ExtractBench':
            if path.exists():
                data = json.loads(path.read_text())
                schema = data.get('schema_definition', data)
                resolved = str(path)
        else:
            if row['benchmark'] == 'mdonigian' and not path.exists():
                path = args.mdonigian
                recovery = 'relocated_pinned_source_verified_by_schema_hash'
            if not path.is_absolute():
                path = ROOT/path
            if path.exists():
                if path not in jsonl_cache:
                    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                    jsonl_cache[path] = {str(r.get('name', r.get('id', i))): r for i,r in enumerate(records)}
                record = jsonl_cache[path].get(row['id'])
                if record:
                    schema = record['model_schema'] if row['benchmark'] == 'SchemaBench-Escape-local' else record['schema']
                    resolved = str(path)
        if schema is None:
            missing.append(dict(benchmark=row['benchmark'], id=row['id'],
                                schema_sha256=row['schema_sha256'], original_source=original,
                                reason='source_missing'))
            continue
        schema = decoded(schema)
        if digest(schema) != row['schema_sha256']:
            raise ValueError('Schema hash mismatch: ' + repr(identity))
        rows.append(dict(benchmark=row['benchmark'], id=row['id'], schema_sha256=row['schema_sha256'],
                         schema=schema, expected_status=row['status'],
                         outside_reasons=row.get('outside_reasons', []),
                         certificate_requirements=row.get('certificate_requirements', []),
                         reference_errors=row.get('reference_errors', []),
                         source_locator=dict(original=original, resolved=resolved, recovery=recovery)))
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output/'tasks.jsonl'
    destination.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
    summary = dict(inventory_count=len(inventory), materialized_count=len(rows),
                   source_missing_count=len(missing),
                   by_benchmark=dict(Counter(r['benchmark'] for r in rows)),
                   expected_statuses=dict(Counter(r['expected_status'] for r in rows)),
                   recoveries=dict(Counter(r['source_locator']['recovery'] for r in rows)),
                   inventory_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
                   manifest_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                   missing=missing,
                   interpretation='Independent feature eligibility, not proof of satisfiability or expected unconditional compilation success. No compiler outcomes used.')
    (args.output/'inventory.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
