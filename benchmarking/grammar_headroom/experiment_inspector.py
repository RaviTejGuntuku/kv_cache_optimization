"""Read-only task catalog and lazy inspection of the frozen slow Vista attempt."""
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

MANIFESTS = {
    'targeted': Path('experiments/specs/targeted_semantic60/tasks.json'),
    'additions': Path('experiments/specs/paper_additions/tasks.json'),
    'boundary': Path('experiments/specs/sequential_mask_comparison/boundary_tasks.json'),
    'expanded': Path('experiments/specs/expanded_comparison/tasks.json'),
    'headroom': Path('experiments/specs/headroom44_202012/tasks.json'),
}
SLOW_RUN = '20261128T051215Z__headroom_unlimited_vista_full_1176025'
SLOW_ID = '55b7ba22afa993a7eb8ad56d'
CANDIDATES = {'T01', 'T03', 'T06', 'T10', 'T12', 'T19', 'B-kb_899_Normalized',
              'B-kb_451_Normalized', 'benchmark-stress-12', 'benchmark-stress-26',
              'benchmark-stress-42', 'benchmark-control-04', 'benchmark-control-16',
              'benchmark-control-19', 'benchmark-stress-27', 'benchmark-stress-43'}


def dumps(value):
    def encode(item, level=0):
        indent = '  ' * level
        if isinstance(item, Decimal):
            if not item.is_finite(): raise ValueError('Non-finite JSON number')
            return str(item)
        if isinstance(item, dict):
            if not item: return '{}'
            return '{\n' + ',\n'.join('  ' + indent + json.dumps(k) + ': ' + encode(v, level+1)
                                     for k, v in item.items()) + '\n' + indent + '}'
        if isinstance(item, list):
            if not item: return '[]'
            return '[\n' + ',\n'.join('  ' + indent + encode(v, level+1) for v in item) + '\n' + indent + ']'
        return json.dumps(item, ensure_ascii=False, allow_nan=False)
    return encode(value)


@lru_cache(maxsize=4)
def tasks(source):
    if source not in MANIFESTS:
        raise ValueError('Unknown task collection')
    return json.loads(MANIFESTS[source].read_text(), parse_float=Decimal)['tasks']


def provenance(task):
    upstream = task.get('upstream_record') or {}
    origin = task.get('provenance') or upstream.get('provenance') or {}
    return dict(benchmark=task.get('benchmark'), upstream_id=task.get('upstream_id') or origin.get('source_id'),
                schema_origin=task.get('schema_origin'), task_origin=task.get('task_origin'),
                source_url=origin.get('source_url'), source_benchmark=upstream.get('source') or origin.get('source'),
                subset=upstream.get('subset') or origin.get('split'),
                schema_sha256=task.get('schema_sha256'), input_sha256=task.get('input_sha256'),
                upstream_record_sha256=task.get('upstream_record_sha256'))


def canonical(value):
    if isinstance(value, dict): return {k:canonical(v) for k,v in sorted(value.items())}
    if isinstance(value, list): return [canonical(v) for v in value]
    return value


def review_selection():
    return json.loads(Path('experiments/specs/sequential_mask_comparison/review_selection.json').read_text())


def schema_features(schema):
    """Schema keyword occurrences, not proofs of reachable runtime behavior."""
    found = defaultdict(list)
    maps = {'properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas'}
    singles = {'additionalProperties', 'unevaluatedProperties', 'propertyNames', 'items',
               'contains', 'unevaluatedItems', 'not', 'if', 'then', 'else'}
    arrays = {'allOf', 'anyOf', 'oneOf', 'prefixItems'}
    def walk(node, path):
        if not isinstance(node, dict): return
        for key, value in node.items():
            pointer = path + '/' + key.replace('~', '~0').replace('/', '~1')
            if key in maps | singles | arrays | {'type', 'enum', 'const', 'required', '$ref', '$dynamicRef', '$dynamicAnchor', 'dependentRequired', 'uniqueItems', 'minItems', 'maxItems', 'minContains', 'maxContains', 'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf', 'minLength', 'maxLength', 'pattern', 'format', 'minProperties', 'maxProperties'}:
                found[key].append(pointer)
            if key in maps and isinstance(value, dict):
                for name, child in value.items():
                    walk(child, pointer+'/'+name.replace('~','~0').replace('/','~1'))
            elif key in singles: walk(value, pointer)
            elif key in arrays and isinstance(value, list):
                for i, child in enumerate(value): walk(child, pointer+'/'+str(i))
    walk(schema, '')
    return dict(sorted(found.items()))


def catalog():
    selection = review_selection()
    rows = []
    by_hash = defaultdict(list)
    for source in MANIFESTS:
        for task in tasks(source):
            key = source + '/' + task['id']
            schema = task['schema']
            title = (schema.get('title') if isinstance(schema, dict) else None) or task.get('name', '')
            row = dict(key=key, source=source, id=task['id'], title=title, **provenance(task),
                       candidate=task['id'] in CANDIDATES,
                       input_kind=(task.get('input') or {}).get('kind', 'witness' if source == 'headroom' else 'unspecified'))
            row['experiments'] = [name for name in ('initial', 'final', 'original_final', 'supporting_features', 'supporting_cases', 'rejection_addendum') if key in selection[name]]
            row['features'] = schema_features(schema)
            rows.append(row)
            by_hash[dumps(canonical(schema))].append(key)
    duplicates = {key: keys for keys in by_hash.values() for key in keys}
    for row in rows:
        row['same_schema_records'] = duplicates[row['key']]
    return dict(rows=rows, record_count=len(rows), distinct_schema_count=len(by_hash),
                selection=selection, scope='Revised Experiment 2: 60 unchanged upstream semantic tasks (46 mdonigian, 14 Benchson): 20 performance opportunities, 25 rich-constraint tasks, 15 extraction controls. Original 60 preserved separately. Selection is targeted, not representative; performance hypotheses are unmeasured. Semantic rubric audits remain pending.')


def detail(key):
    source, sep, identity = key.partition('/')
    if not sep or source not in MANIFESTS:
        raise ValueError('Unknown task key')
    task = next((t for t in tasks(source) if t['id'] == identity), None)
    if task is None:
        raise ValueError('Unknown task key')
    return dict(key=key, task=task, provenance=provenance(task),
                original_schema=(task.get('upstream_record') or {}).get('schema'),
                review=dict(experiments=[name for name in ('initial', 'final', 'original_final', 'supporting_features', 'supporting_cases', 'rejection_addendum') if key in review_selection()[name]], features=schema_features(task['schema']), stratum=task.get('stratum'), selection_profile=task.get('selection_profile'), expected_rejection_reason=task.get('expected_rejection_reason'), purpose=task.get('selection_reason'), prompt_origin=task.get('prompt_origin'), input_adaptation=task.get('input_adaptation'), source_provenance=task.get('provenance'), semantic_scoring=task.get('semantic_scoring', 'Rubric audit pending; do not assume reference exact match'), probes=task.get('probes', [])),
                effective_schema=task['schema'], schema_text=dumps(task['schema']),
                original_schema_text=dumps((task.get('upstream_record') or {}).get('schema')))


def schema_bundle():
    out = BytesIO()
    with ZipFile(out, 'w', ZIP_DEFLATED) as archive:
        entries = catalog()
        archive.writestr('index.json', dumps(entries))
        for row in entries['rows']:
            archive.writestr(row['key']+'.schema.json', dumps(detail(row['key'])['effective_schema']))
    return out.getvalue()


@lru_cache(maxsize=1)
def slow_record(root):
    path = Path(root)/SLOW_RUN/'attempts'/(SLOW_ID+'.json')
    record = json.loads(path.read_text())
    if record.get('attempt_id') != SLOW_ID:
        raise ValueError('Unexpected slow-attempt identity')
    return record


def call_metadata(record, index):
    call = record['calls'][index]
    hole = call.get('hole') or {}
    return dict(index=index, phase=call.get('phase'), target=hole.get('target'), kind=hole.get('kind'),
                hole_index=hole.get('index'), seconds=call.get('seconds'),
                input_tokens=len(call.get('input_ids', [])), output_tokens=len(call.get('output_ids', [])),
                finish_reason=call.get('finish_reason'), prefill_wall_seconds=call.get('prefill_wall_seconds'),
                decode_wall_seconds=call.get('decode_wall_seconds'))


def slow(root, index=None, document=None):
    record = slow_record(str(Path(root).resolve()))
    if document == 'schema':
        return record['effective_schema']
    if document == 'output':
        return record.get('value', record.get('output'))
    if document not in (None, 'schema', 'output'):
        raise ValueError('Unknown slow document')
    if index is not None:
        if not 0 <= index < len(record['calls']):
            raise ValueError('Call index outside saved attempt')
        call = record['calls'][index]
        return dict(metadata=call_metadata(record, index), input_text=call.get('input_text'),
                    output_text=call.get('text'), hole=call.get('hole'))
    calls = [call_metadata(record, i) for i in range(len(record['calls']))]
    counts = Counter(t['packet']['breakpoint'] for t in record['trace'])
    final_calls = [c for c in calls if c['phase'] == 'final']
    counts_chosen = [dict(target=t['packet']['target'], answer=t.get('wire'))
                     for t in record['trace'] if t['packet']['breakpoint'] == 'COUNT']
    longest = max(record['trace'], key=lambda t:len(t.get('wire', '')))
    return dict(attempt_id=SLOW_ID, model=record['model'], task_id=record['task_id'],
                source_path=str(Path(root)/SLOW_RUN/'attempts'/(SLOW_ID+'.json')),
                status=record['status'], schema_valid=record.get('schema_valid'),
                experiment_config=record['experiment_config'], budgets=record['budgets'],
                timings=record['timings'], work=record.get('work'),
                output_bytes=record.get('document_bytes'), answer_tokens=record.get('final_tokens'),
                reasoning_tokens=record.get('reasoning_tokens'), hole_count=len(record['trace']),
                hole_kinds=dict(counts), counts_chosen=counts_chosen,
                longest_value=dict(target=longest['packet']['target'], response_characters=len(longest['wire']),
                                   seconds=longest['call'].get('seconds'),
                                   output_tokens=len(longest['call']['output_ids'])),
                final_calls_seconds=sum(c.get('seconds') or 0 for c in final_calls),
                outside_final_calls_seconds=record['timings']['T_final']-sum(c.get('seconds') or 0 for c in final_calls),
                calls=calls, initial_prompt=record['prompt'],
                interpretation='This is the old concise-v1 witness-generation protocol, not the new sequential protocol. No source extraction task was supplied. Success reached the retained 32768-byte output bound; not natural termination. Host and GPU components may overlap: do not add them into a time breakdown. Time outside model calls is not attributed to a specific subsystem by this trace.')
