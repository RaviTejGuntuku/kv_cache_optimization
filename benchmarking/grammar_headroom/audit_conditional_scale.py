"""Measure written conditional size and conservative field-overlap groups.

Not a compiler, feasibility solver, or complete reference-aware dependency graph.
"""
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .audit_composition_patterns import children
from .audit_conservative_conditionals import bare, schemas


def footprint(s, prefix=()):
    """Named fields touched; * denotes a broad/unknown local constraint."""
    if s is False:
        return {prefix + ('*',)}
    if not isinstance(s, dict):
        return set()
    out = set()
    for name in s.get('required', []) if isinstance(s.get('required'), list) else []:
        out.add(prefix + (name,))
    for key in ('$ref', '$dynamicRef', 'minProperties', 'maxProperties', 'dependentRequired', 'dependencies', 'dependentSchemas'):
        if key in s:
            out.add(prefix + ('*',))
    for key, name, sub in children(s, definitions=False):
        if key == 'properties':
            out.add(prefix + (name,))
            out.update(footprint(sub, prefix + (name,)))
        elif key in {'allOf', 'anyOf', 'oneOf', 'if', 'then', 'else', 'not'}:
            out.update(footprint(sub, prefix))
        else:
            out.add(prefix + ('*',))
    # Non-object assertions constrain the current instance, not a named child.
    if not out and set(bare(s)) - {'type', '$schema', '$id', '$defs', 'definitions'}:
        out.add(prefix + ('*',))
    return out


def simple_guard(s):
    s = bare(s)
    if not isinstance(s, dict) or set(s) - {'properties', 'required'} or len(s.get('properties', {})) != 1:
        return None
    field, p = next(iter(s['properties'].items()))
    p = bare(p)
    if not isinstance(p, dict) or len(p) != 1 or not set(p) <= {'const', 'enum'}:
        return None
    values = [p['const']] if 'const' in p else p['enum']
    if any(isinstance(v, (dict, list)) for v in values) or set(s.get('required', [])) - {field}:
        return None
    return {'field': field, 'values': values, 'requires_presence': field in s.get('required', [])}


def audit(root):
    records = []
    scopes = {}

    def walk(s, path='#', base=(), depth=0):
        if not isinstance(s, dict):
            return
        if 'if' in s:
            reads = footprint(s['if'])
            effects = footprint(s.get('then', True)) | footprint(s.get('else', True))
            records.append(dict(path=path, scope=list(base), nesting=depth,
                                guard=simple_guard(s['if']),
                                reads=[list(base + p) for p in sorted(reads)],
                                effects=[list(base + p) for p in sorted(effects)]))
        for key, name, sub in children(s):
            p = path + '/' + key + ('/' + name if name else '')
            if key in {'$defs', 'definitions'}:
                b = ('@definition', p)
            elif key == 'properties':
                b = base + (name,)
            elif key in {'items', 'prefixItems', 'contains', 'additionalItems', 'unevaluatedItems'}:
                b = base + ('[]',)
            elif key in {'patternProperties', 'additionalProperties', 'propertyNames', 'unevaluatedProperties'}:
                b = base + ('*',)
            else:
                b = base
            scopes.setdefault(b, sub)
            walk(sub, p, b, depth + int('if' in s and key in {'if', 'then', 'else'}))

    scopes[()] = root
    walk(root)
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def overlap(a, b):
        for x in a:
            for y in b:
                if all(u == v or '*' in (u, v) for u, v in zip(x, y)):
                    return True
        return False

    edges = []
    for i, a in enumerate(records):
        for j in range(i):
            b = records[j]
            if overlap(a['reads'] + a['effects'], b['reads'] + b['effects']):
                parent[find(i)] = find(j)
                edges.append([j, i])
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)
    components = []
    for ids in groups.values():
        rs = [records[i] for i in ids]
        controllers = {(tuple(r['scope']), r['guard']['field']) for r in rs if r['guard']}
        components.append({'conditions': len(ids), 'members': ids,
                           'simple_controller_fields': len(controllers),
                           'opaque_guards': sum(r['guard'] is None for r in rs)})
    switches = []
    bycontroller = defaultdict(list)
    for i, r in enumerate(records):
        if r['guard']:
            bycontroller[tuple(r['scope']), r['guard']['field']].append(i)
    for (scope, field), ids in bycontroller.items():
        if len(ids) < 2:
            continue
        base = scopes.get(scope, {})
        prop = base.get('properties', {}).get(field, {}) if isinstance(base, dict) else {}
        enum = prop.get('enum') if isinstance(prop, dict) else None
        constants = {json.dumps(v, sort_keys=True) for i in ids for v in records[i]['guard']['values']}
        switches.append({'scope': list(scope), 'field': field, 'tests': len(ids),
                         'distinct_test_constants': len(constants),
                         'declared_enum_size': len(enum) if enum is not None else None,
                         'required_at_scope': isinstance(base, dict) and isinstance(base.get('required'), list) and field in base['required']})
    return {'conditional_count': len(records), 'max_nesting': max((r['nesting'] + 1 for r in records), default=0),
            'largest_overlap_component': max((c['conditions'] for c in components), default=0),
            'components': components, 'shared_controller_groups': switches,
            'records': records, 'edges': edges}


def self_test():
    def cond(a, b):
        return {'if': {'properties': {a: {'const': True}}}, 'then': {'required': [b]}}
    assert audit({'allOf': [cond('a', 'b'), cond('c', 'd')]})['largest_overlap_component'] == 1
    assert audit({'allOf': [cond('a', 'b'), cond('b', 'c')]})['largest_overlap_component'] == 2
    assert audit({'properties': {'x': cond('a', 'b'), 'y': cond('a', 'b')}})['largest_overlap_component'] == 1
    assert audit({'examples': [cond('a', 'b')]})['conditional_count'] == 0


def main():
    self_test()
    rows = []
    for meta, schema in schemas():
        assert hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() == meta['schema_sha256']
        rows.append({'benchmark': meta['benchmark'], 'id': meta['id'], 'schema_sha256': meta['schema_sha256'],
                     'reference_review': meta['recursive_reference'] == 'True' or meta['unresolved_reference'] == 'True', **audit(schema)})
    summary = {}
    for b in sorted({r['benchmark'] for r in rows}):
        pool = [r for r in rows if r['benchmark'] == b]
        cs = [r for r in pool if r['conditional_count']]
        counts = sorted(r['conditional_count'] for r in cs)
        summary[b] = {'total': len(pool), 'with_if': len(cs),
                      'count_histogram': dict(sorted(Counter(counts).items())),
                      'median_if': statistics.median(counts) if counts else 0,
                      'p95_if_nearest_rank': counts[math.ceil(.95*len(counts))-1] if counts else 0,
                      'max_if': max(counts, default=0),
                      'max_overlap_component': max((r['largest_overlap_component'] for r in cs), default=0),
                      'schemas_largest_overlap_le_3': sum(r['largest_overlap_component'] <= 3 for r in cs),
                      'schemas_largest_overlap_le_6': sum(r['largest_overlap_component'] <= 6 for r in cs)}
    Path('docs/conditional_scale_audit.json').write_text(json.dumps({'method': 'Explicit syntax incl definitions; named-field/prefix/wildcard overlap, not proven independence; no reference expansion or base-constraint bridge analysis.', 'summary': summary, 'rows': rows}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
