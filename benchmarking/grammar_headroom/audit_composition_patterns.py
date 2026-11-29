"""Structural screening, not schema validation or a complexity classifier."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote

OPS = {'allOf', 'anyOf', 'oneOf'}
MAPS = {'properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas'}
SINGLE = {'additionalProperties', 'additionalItems', 'contains', 'propertyNames',
          'unevaluatedProperties', 'unevaluatedItems', 'not', 'if', 'then', 'else'}
CHILD = {'properties', 'patternProperties', 'items', 'prefixItems', 'contains',
         'additionalProperties', 'additionalItems', 'unevaluatedProperties',
         'unevaluatedItems', 'propertyNames'}


def children(s, definitions=True):
    for k, v in s.items():
        if k in MAPS or k == 'dependencies':
            if not definitions and k in {'$defs', 'definitions'}:
                continue
            if isinstance(v, dict):
                for name, sub in v.items():
                    if isinstance(sub, (dict, bool)):
                        yield k, name, sub
        elif k in OPS or k in {'items', 'prefixItems'}:
            if isinstance(v, list):
                for i, sub in enumerate(v):
                    if isinstance(sub, (dict, bool)):
                        yield k, str(i), sub
            elif k == 'items' and isinstance(v, (dict, bool)):
                yield k, '', v
        elif k in SINGLE and isinstance(v, (dict, bool)):
            yield k, '', v


def analyze(root, ignore_singletons=False):
    result = {'counts': dict.fromkeys(sorted(OPS), 0), 'nested_syntax': False,
              'same_instance_nested_syntax': False, 'sibling_operators': False,
              'nested_following_local_refs': False, 'same_instance_following_local_refs': False,
              'unresolved_reference': False, 'recursive_reference': False,
              'conditionals_or_not': False, 'examples': []}

    def mark(key, path):
        result[key] = True
        if len(result['examples']) < 8:
            result['examples'].append({'kind': key, 'path': path})

    def operators(s):
        return {k for k in OPS.intersection(s) if not ignore_singletons or
                not isinstance(s[k], list) or len(s[k]) != 1}

    def syntax(s, ancestor=False, same=False, path='#'):
        if not isinstance(s, dict):
            return
        present = operators(s)
        for k in present:
            result['counts'][k] += 1
        if len(present) > 1:
            mark('sibling_operators', path)
        if present and ancestor:
            mark('nested_syntax', path)
        if present and same:
            mark('same_instance_nested_syntax', path)
        if any(k in s for k in ('if', 'then', 'else', 'not', 'dependentSchemas', 'dependencies')):
            result['conditionals_or_not'] = True
        for k, name, sub in children(s):
            reset = k in {'$defs', 'definitions'}
            syntax(sub, False if reset else ancestor or k in present,
                   False if reset or k in CHILD else same or k in present,
                   path + '/' + k + ('/' + name if name else ''))

    syntax(root)
    # Follow only root-document JSON Pointers. Embedded resource IDs are not
    # resolved; flag rather than guess their scope. Finite state visitation avoids
    # exponential expansion. This checks potential paths, not satisfiable paths.
    visited = set()

    def graph(s, ancestor=False, same=False, via_ref=False, scoped=False, stack=(), path='#'):
        if not isinstance(s, dict):
            return
        if id(s) in stack:
            result['recursive_reference'] = True
            return
        state = (id(s), ancestor, same, via_ref, scoped)
        if state in visited:
            return
        visited.add(state)
        stack = stack + (id(s),)
        scoped = scoped or (s is not root and ('$id' in s or 'id' in s))
        present = operators(s)
        if present and ancestor and via_ref:
            mark('nested_following_local_refs', path)
        if present and same and via_ref:
            mark('same_instance_following_local_refs', path)
        for keyword in ('$ref', '$dynamicRef', '$recursiveRef'):
            if keyword not in s:
                continue
            ref = s[keyword]
            if keyword != '$ref' or scoped or not isinstance(ref, str) or not (ref == '#' or ref.startswith('#/')):
                result['unresolved_reference'] = True
                continue
            try:
                target = root
                if ref != '#':
                    for part in unquote(ref[2:]).split('/'):
                        part = part.replace('~1', '/').replace('~0', '~')
                        target = target[int(part)] if isinstance(target, list) else target[part]
                if not isinstance(target, (dict, bool)):
                    raise ValueError('Reference target is not a schema')
                graph(target, ancestor, same, True, scoped, stack, path + ' -> ' + ref)
            except (KeyError, IndexError, ValueError, TypeError):
                result['unresolved_reference'] = True
        for k, name, sub in children(s, definitions=False):
            graph(sub, ancestor or k in present, False if k in CHILD else same or k in present,
                  via_ref, scoped, stack, path + '/' + k + ('/' + name if name else ''))

    graph(root)
    result['has_operators'] = any(result['counts'].values())
    result['nested_screen'] = result['nested_syntax'] or result['nested_following_local_refs']
    result['interaction_screen'] = (result['same_instance_nested_syntax'] or
                                    result['same_instance_following_local_refs'] or result['sibling_operators'])
    return result


def self_test():
    assert not analyze({'examples': [{'anyOf': [{}]}]})['has_operators']
    assert not analyze({'properties': {'anyOf': {'type': 'string'}}})['has_operators']
    assert analyze({'allOf': [{'anyOf': [{}, {}]}]})['same_instance_nested_syntax']
    x = analyze({'anyOf': [{'properties': {'x': {'anyOf': [{}, {}]}}}]})
    assert x['nested_syntax'] and not x['same_instance_nested_syntax']
    x = analyze({'allOf': [{'$ref': '#/$defs/a'}], '$defs': {'a': {'anyOf': [{}, {}]}}})
    assert not x['nested_syntax'] and x['same_instance_following_local_refs']
    assert analyze({'$ref': '#'})['recursive_reference']
    assert analyze({'anyOf': [{}], 'oneOf': [{}]})['sibling_operators']
    assert not analyze({'allOf': [{'anyOf': [{}, {}]}]}, True)['nested_screen']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extra', type=Path, required=True, help='Downloaded Benchson, mdonigian, ExtractBench files')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    self_test()
    rows, sources = [], []

    def add(bench, ident, schema, source):
        while isinstance(schema, str):
            schema = json.loads(schema)
        simplified = analyze(schema, ignore_singletons=True)
        rows.append({'benchmark': bench, 'id': ident, 'source': source,
                     'schema_sha256': hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest(),
                     'nested_without_singletons': simplified['nested_screen'],
                     'interaction_without_singletons': simplified['interaction_screen'],
                     **analyze(schema)})

    def record(p):
        sources.append({'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})

    for name in ('benchson', 'mdonigian'):
        p = a.extra / (name + '.jsonl')
        record(p)
        for line in p.read_text().splitlines():
            r = json.loads(line)
            add(name, r.get('name', r.get('id')), r['schema'], str(p))
    for name in ('research', '10kq', 'credit_agreement', 'resume', 'swimming'):
        p = a.extra / (name + '.json')
        record(p)
        s = json.loads(p.read_text())
        add('ExtractBench', name, s.get('schema_definition', s), str(p))
    import pyarrow.parquet as pq
    revision = '5bd0f4640badc6f3f02df796421d21cb0ca0b141'
    cache = Path.home() / '.cache/huggingface/hub/datasets--epfl-dlab--JSONSchemaBench/snapshots' / revision
    for p in sorted(cache.glob('*/test-*.parquet')):
        record(p)
        for r in pq.read_table(p).to_pylist():
            add('JSONSchemaBench-test', p.parent.name + '/' + str(r['unique_id']), r['json_schema'], str(p))
    p = Path('experiments/data/schema-benchmark-selection-cache/source-index.json')
    record(p)
    for r in json.loads(p.read_text())['files']:
        if r.get('ok') and Path(r['path']).exists():
            f = Path(r['path'])
            record(f)
            add('SchemaBench-Complex-subset', r['name'], json.loads(f.read_text()), r['id'])
    p = Path('experiments/data/schema-json-followup/translation_test.jsonl')
    record(p)
    for i, line in enumerate(p.read_text().splitlines()):
        r = json.loads(line)
        add('SchemaBench-Escape-local', str(i), r['model_schema'], str(p))
    summary = {}
    for bench in sorted({r['benchmark'] for r in rows}):
        group = [r for r in rows if r['benchmark'] == bench]
        summary[bench] = {'total': len(group), **{k: sum(r[k] for r in group) for k in
            ('has_operators', 'nested_syntax', 'nested_screen', 'interaction_screen',
             'sibling_operators', 'unresolved_reference', 'recursive_reference', 'conditionals_or_not',
             'nested_without_singletons', 'interaction_without_singletons')}}
    a.output.write_text(json.dumps({'date': '2026-11-23', 'summary': summary, 'sources': sources, 'rows': rows}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
