"""Freeze twenty structural controls from cached, original benchmark schemas."""
import collections
import copy
import hashlib
import json
from pathlib import Path
import warnings

from jsonschema.validators import validator_for
from .schema_complexity import measure
from .schema_required_depth import required_depth
from .structured_generation_protocol import SOURCE, digest, schema_nodes

DEST = Path('experiments/specs/structured_generation_headroom/suite44')
REVISION = '5bd0f4640badc6f3f02df796421d21cb0ca0b141'
SALT = 'headroom-controls-20261110-v1'
QUOTAS = {'flat': 4, 'nested': 4, 'variant': 2}


def stratum(schema, metrics):
    m = metrics
    if (m['recursive'] or m['unresolved_refs'] or m['max_data_depth'] > 4
            or m['reachable_schema_nodes'] > 50 or m['max_object_width'] > 12):
        return None
    if not isinstance(schema, dict) or schema.get('type') != 'object' or not schema.get('required'):
        return None
    if m['choice_sites'] + m['conditional_sites'] == 0:
        if m['max_data_depth'] == 1:
            return 'flat'
        if m['max_data_depth'] >= 2:
            return 'nested'
    if (m['choice_sites'] + m['conditional_sites'] == 1 and m['choice_alternatives'] <= 2):
        return 'variant'
    return None


def pool():
    import pyarrow.parquet as pq
    folder = Path.home()/'.cache/huggingface/hub/datasets--epfl-dlab--JSONSchemaBench/snapshots'/REVISION
    for path in sorted(folder.glob('*/*.parquet')):
        for row in pq.read_table(path).to_pylist():
            yield dict(source='JSONSchemaBench', source_id=str(row['unique_id']), split=path.parent.name,
                       revision=REVISION, schema=json.loads(row['json_schema']),
                       source_url=f'https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/resolve/{REVISION}/{path.parent.name}/{path.name}')
    index = Path('experiments/data/schema-benchmark-selection-cache/source-index.json')
    for row in json.loads(index.read_text())['files']:
        if row['ok']:
            yield dict(source='SchemaBench', source_id=row['name'], split='Complex', revision=None,
                       schema=json.loads(Path(row['path']).read_text()), source_file_id=row['id'],
                       source_url='https://drive.google.com/uc?export=download&id='+row['id'],
                       source_cache_file_sha256=hashlib.sha256(Path(row['path']).read_bytes()).hexdigest())


def witness(schema):
    from hypothesis import given, settings, Phase, HealthCheck
    from hypothesis_jsonschema import from_schema
    values = []
    @settings(max_examples=1, deadline=None, database=None, derandomize=True,
              phases=[Phase.generate], suppress_health_check=list(HealthCheck))
    @given(from_schema(schema))
    def draw(value):
        values.append(value)
    draw()
    value = values[0]
    validator_for(schema)(schema).validate(value)
    return value


def main():
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    if DEST.exists():
        raise RuntimeError('Refusing to overwrite frozen suite')
    stress = json.loads((SOURCE/'tasks.json').read_text())
    seen = {digest(json.loads(Path(t['schema_path']).read_text())) for t in stress}
    candidates = collections.defaultdict(list)
    excluded = collections.Counter()
    for row in pool():
        schema = row['schema']
        try:
            sha = digest(schema)
            if sha in seen:
                excluded['duplicate'] += 1
                continue
            seen.add(sha)
            cls = validator_for(schema)
            cls.check_schema(schema)
            m = measure(schema)
            group = stratum(schema, m)
            if group is None:
                excluded['structure'] += 1
                continue
            if any(cls(schema).is_valid(x) for x in [{}, [], None, '', 0, False]):
                excluded['trivial_witness'] += 1
                continue
            nodes = [n for n, _ in schema_nodes(schema)]
            if not any(n.get('type') in ['string','integer','number','boolean']
                       and 'const' not in n and len(n.get('enum', [0,1])) > 1 for n in nodes):
                excluded['constant_only_or_no_scalar_choices'] += 1
                continue
            row.update(metrics=m, stratum=group, canonical_schema_sha256=sha)
            candidates[row['source'], group].append(row)
        except Exception as error:
            excluded['integrity_'+type(error).__name__] += 1
    selected, failures = [], []
    for source in ('JSONSchemaBench','SchemaBench'):
        for group, count in QUOTAS.items():
            ordered = sorted(candidates[source,group], key=lambda r:digest([SALT,r['canonical_schema_sha256']]))
            accepted = 0
            for row in ordered:
                try:
                    value = witness(row['schema'])
                except Exception as error:
                    failures.append(dict(source=source, source_id=row['source_id'],
                                         reason='witness_construction_'+type(error).__name__))
                    continue
                selected.append((row,value))
                accepted += 1
                if accepted == count:
                    break
            if accepted != count:
                raise RuntimeError(f'Insufficient {source}/{group}: wanted {count}, found {accepted}')
    DEST.mkdir(parents=True)
    rows = [dict(t, cohort='stress') for t in stress]
    for number, (original, value) in enumerate(selected, 1):
        row = copy.deepcopy(original)
        schema = row.pop('schema')
        task_id = f'benchmark-control-{number:02d}'
        path = DEST/'schemas'/(task_id+'.schema.json')
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(schema, ensure_ascii=True, indent=2)+'\n')
        examples = DEST/'examples'/(task_id+'.examples.json')
        examples.parent.mkdir(exist_ok=True)
        validator = validator_for(schema)(schema)
        invalid = []
        for key in value:
            changed = copy.deepcopy(value)
            del changed[key]
            errors = list(validator.iter_errors(changed))
            if errors:
                e = errors[0]
                invalid.append(dict(instance=changed, validator=e.validator, schema_path=list(e.schema_path)))
                break
        assert invalid
        examples.write_text(json.dumps(dict(valid=[value],invalid=invalid), ensure_ascii=True, indent=2)+'\n')
        row.update(task_id=task_id, title=schema.get('title',row['source_id']), cohort='easier',
                   schema_path=str(path), examples_path=str(examples), schema_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   required_depth_estimate=required_depth(schema), tier='easier-'+row['stratum'],
                   selection_reason='Original corpus schema, deterministic structural-stratum selection before backend/model outcomes')
        rows.append(row)
    (DEST/'tasks.json').write_text(json.dumps(rows,indent=2)+'\n')
    (DEST/'selection_audit.json').write_text(json.dumps(dict(salt=SALT, quotas=QUOTAS,
        candidate_counts={f'{k[0]}/{k[1]}':len(v) for k,v in candidates.items()},
        exclusions=dict(excluded), witness_construction_exclusions=failures,
        source_index_sha256=hashlib.sha256(Path('experiments/data/schema-benchmark-selection-cache/source-index.json').read_bytes()).hexdigest(),
        schema_manifest_sha256=hashlib.sha256((DEST/'tasks.json').read_bytes()).hexdigest(),
        selected=[dict(task_id=t['task_id'],source=t['source'],source_id=t['source_id'],stratum=t['stratum']) for t in rows if t['cohort']=='easier']),indent=2)+'\n')
    print(json.dumps(dict(tasks=len(rows),selected=[(t['task_id'],t['source_id']) for t in rows if t['cohort']=='easier'])))


if __name__ == '__main__':
    main()
