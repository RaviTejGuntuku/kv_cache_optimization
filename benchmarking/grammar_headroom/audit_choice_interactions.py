"""Conservative field-footprint audit of applicator composition; not a compiler.

Exact field overlap is flagged, not simplified away. Wildcard/collection scope
overlap is sent to review. No claim of semantic equivalence or SAT complexity.
"""
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

from .audit_composition_patterns import OPS, children

ANNOTATIONS = {'title', 'description', 'default', 'examples', '$comment', '$schema',
               '$id', 'id', '$anchor', 'readOnly', 'writeOnly', 'deprecated',
               'evaluation_config', '$defs', 'definitions'}
SCALAR = {'type', 'enum', 'const', 'minimum', 'maximum', 'exclusiveMinimum',
          'exclusiveMaximum', 'multipleOf', 'pattern', 'minLength', 'maxLength', 'format'}


def audit(root, revisit_contexts=False):
    nodes = {}
    issues = set()

    def target(s):
        ref = s.get('$ref')
        if ref is None:
            return None
        if not isinstance(ref, str) or not (ref == '#' or ref.startswith('#/')):
            raise ValueError('unresolved_reference')
        t = root
        if ref != '#':
            for p in unquote(ref[2:]).split('/'):
                p = p.replace('~1', '/').replace('~0', '~')
                t = t[int(p)] if isinstance(t, list) else t[p]
        return t

    def register(s, stack=()):
        if not isinstance(s, dict):
            return
        if id(s) in stack:
            raise ValueError('recursive_reference')
        if id(s) in nodes:
            return
        nodes[id(s)] = s
        stack += (id(s),)
        if '$dynamicRef' in s or '$recursiveRef' in s:
            raise ValueError('dynamic_reference')
        if s is not root and ('$id' in s or 'id' in s):
            issues.add('embedded_resource_scope')
        t = target(s)
        if t is not None:
            register(t, stack)
        for _, _, sub in children(s, definitions=False):
            register(sub, stack)

    register(root)

    @lru_cache(None)
    def footprint(ident):
        s = nodes[ident]
        paths = set()
        t = target(s)
        if isinstance(t, dict):
            paths.update(footprint(id(t)))
        for k, v in s.items():
            if k in SCALAR:
                paths.add(())
                if (k == 'const' and isinstance(v, (dict, list))) or (k == 'enum' and any(isinstance(z, (dict, list)) for z in v)):
                    paths.add(('*',))
            elif k == 'required':
                paths.update((name,) for name in v)
            elif k in {'dependentRequired', 'dependencies'}:
                paths.update((name,) for name in v)
                for dep in v.values():
                    if isinstance(dep, list):
                        paths.update((name,) for name in dep)
            elif k not in ANNOTATIONS | OPS | {'$ref', 'properties', 'if', 'then', 'else', 'not', 'dependentSchemas'}:
                # Object closure, regex keys, collection counts, unknown dialect
                # keywords: retain uncertainty rather than infer independence.
                paths.add(('*',))
        for k, name, sub in children(s, definitions=False):
            if not isinstance(sub, dict):
                if sub is False:
                    paths.add((name,) if k == 'properties' else ('*',))
                continue
            subpaths = footprint(id(sub))
            if k == 'properties':
                paths.update((name,) + p for p in subpaths)
            elif k in {'items', 'prefixItems', 'additionalProperties', 'patternProperties',
                       'contains', 'propertyNames', 'additionalItems', 'unevaluatedItems', 'unevaluatedProperties'}:
                paths.add(('*',))
            else:
                paths.update(subpaths)
                if k == 'dependentSchemas':
                    paths.add((name,))
        return frozenset(paths)

    def getfp(s, base):
        return {base + p for p in footprint(id(s))} if isinstance(s, dict) else {base + ('*',)} if s is False else set()

    records = []
    visits = {}

    def visit(s, base=(), parents=(), guard=(), path='#'):
        if not isinstance(s, dict):
            return
        state = (id(s), base, guard, parents if revisit_contexts else ())
        if state in visits:
            if visits[state] != parents:
                issues.add('shared_reference_context')
            return
        visits[state] = parents
        t = target(s)
        if t is not None:
            visit(t, base, parents, guard, path + ' -> ' + s['$ref'])
        local = {}
        for k in sorted(OPS.intersection(s)):
            # Transparent single-operand wrappers do not combine choices.
            if len(s[k]) <= 1:
                continue
            idx = len(records)
            fps = [getfp(sub, base) for sub in s[k]]
            records.append(dict(kind=k, base=base, parents=parents, guard=guard,
                                path=path + '/' + k, branches=fps, fp=set().union(*fps)))
            local[k] = idx
        for k, name, sub in children(s, definitions=False):
            p, g, b = parents, guard, base
            if k in local:
                p += ((local[k], int(name)),)
                if k in {'anyOf', 'oneOf'}:
                    g += ((local[k], int(name)),)
            if k == 'properties':
                b += (name,)
            elif k in {'items', 'prefixItems', 'contains', 'additionalItems', 'unevaluatedItems'}:
                b += ('[]',)
            elif k in {'additionalProperties', 'patternProperties', 'propertyNames', 'unevaluatedProperties'}:
                b += ('*',)
            visit(sub, b, p, g, path + '/' + k + ('/' + name if name else ''))

    visit(root)
    conflicts, reviews = [], []

    def overlap(a, b):
        exact = {p for p in a & b if '*' not in p and '[]' not in p}
        if exact:
            return 'conflict', sorted('/' + '/'.join(p) for p in exact)
        if not any('*' in p or '[]' in p for p in a | b):
            return None, []
        # Prefix constraints can couple parent and descendant choices. Do not
        # assume independence when exact finite-field analysis cannot decide it.
        for x in a:
            for y in b:
                if not any(c in p for p in (x, y) for c in ('*', '[]')):
                    continue
                n = min(len(x), len(y))
                if all(u == v or '*' in (u, v) for u, v in zip(x[:n], y[:n])):
                    return 'review', []
        return None, []

    by_base = defaultdict(list)
    for i, r in enumerate(records):
        by_base[r['base']].append(i)
        if '*' in r['base']:
            issues.add('dynamic_property_scope')
    pairs = set()
    for j, b in enumerate(records):
        for depth in range(len(b['base']) + 1):
            for i in by_base[b['base'][:depth]]:
                if i != j:
                    pairs.add(tuple(sorted((i, j))))
    for i in sorted({i for i, _ in pairs}):
        a = records[i]
        for j in sorted(j for left, j in pairs if left == i):
            b = records[j]
            ga, gb = dict(a['guard']), dict(b['guard'])
            if any(ga[k] != gb[k] for k in ga.keys() & gb.keys()):
                continue  # Different construction branches of a union.
            ancestor = next((branch for parent, branch in b['parents'] if parent == i), None)
            if ancestor is not None:
                if a['kind'] == 'allOf':
                    # The parent only composes with this child when a different
                    # conjunct also constrains the child's decision footprint.
                    afp = set().union(*(fp for k, fp in enumerate(a['branches']) if k != ancestor))
                    status, fields = overlap(afp, b['fp'])
                elif a['base'] == b['base']:
                    # Same instance is not necessarily the same choice: e.g.
                    # string-versus-object, then which object fields to include.
                    status, fields = 'review', ['/' + '/'.join(a['base'])]
                else:
                    other = set().union(*(fp for k, fp in enumerate(a['branches']) if k != ancestor))
                    status, fields = overlap(other, b['fp'])
                    if status:
                        status = 'review'  # Outer alternatives may also constrain the child.
            else:
                status, fields = overlap(a['fp'], b['fp'])
            detail = {'first': a['path'], 'second': b['path'], 'fields': fields,
                      'first_base': list(a['base']), 'second_base': list(b['base'])}
            if status == 'conflict' and all(f in {'/' + '/'.join(a['base']), '/' + '/'.join(b['base'])} for f in fields):
                # A shared object type is not itself a shared semantic choice.
                status = 'review'
            if status == 'conflict':
                conflicts.append(detail)
            elif status == 'review':
                reviews.append(detail)
    status = 'reject' if conflicts else 'review' if reviews or issues else 'pass'
    return dict(status=status, operators=len(records), conflicts=conflicts,
                reviews=reviews, issues=sorted(issues))


def self_test():
    assert audit({'anyOf': [{'type': 'string'}, {'type': 'null'}]})['status'] == 'pass'
    assert audit({'properties': {'a': {'anyOf': [{'type': 'string'}, {'type': 'null'}]},
                                'b': {'anyOf': [{'type': 'number'}, {'type': 'null'}]}}})['status'] == 'pass'
    assert audit({'allOf': [{'anyOf': [{'type': 'string'}, {'type': 'number'}]}, {'type': 'string'}]})['status'] == 'review'
    assert audit({'allOf': [{'properties': {'a': {'anyOf': [{'type': 'string'}, {'type': 'null'}]}}},
                           {'properties': {'b': {'type': 'boolean'}}}]})['status'] == 'pass'
    assert audit({'allOf': [{'properties': {'a': {'anyOf': [{'type': 'string'}, {'type': 'null'}]}}},
                           {'properties': {'a': {'type': 'string'}}}]})['status'] == 'review'
    assert audit({'allOf': [{'properties': {'a': {'const': True}}}, {'required': ['a']}],
                  'oneOf': [{'properties': {'b': {'const': True}}}, {'properties': {'b': {'const': False}}}]})['status'] == 'pass'


def main():
    self_test()
    import pyarrow.parquet as pq
    previous = list(csv.DictReader(open('docs/composition_patterns.csv')))
    loaded = {}
    results = []
    for row in previous:
        src = row['source']
        bench = row['benchmark']
        if bench == 'SchemaBench-Complex-subset':
            schema = json.loads(Path('experiments/data/schema-benchmark-selection-cache/schemabench', src + '.json').read_text())
        elif bench == 'JSONSchemaBench-test':
            if src not in loaded:
                loaded[src] = {str(r['unique_id']): r['json_schema'] for r in pq.read_table(src).to_pylist()}
            schema = loaded[src][row['id'].split('/', 1)[1]]
        elif bench == 'ExtractBench':
            s = json.loads(Path(src).read_text())
            schema = s.get('schema_definition', s)
        else:
            if src not in loaded:
                rs = [json.loads(line) for line in Path(src).read_text().splitlines()]
                loaded[src] = {str(r.get('name', r.get('id', i))): r for i, r in enumerate(rs)}
            r = loaded[src][row['id']]
            schema = r['model_schema'] if bench == 'SchemaBench-Escape-local' else r['schema']
        while isinstance(schema, str):
            schema = json.loads(schema)
        # Prior flags are carried forward conservatively, not called composition.
        if row['recursive_reference'] == 'True' or row['unresolved_reference'] == 'True':
            verdict = dict(status='reference_review', issues=['reference_or_recursion'])
        else:
            try:
                verdict = audit(schema)
            except (ValueError, KeyError, IndexError, RecursionError, TypeError) as e:
                verdict = dict(status='review', issues=[type(e).__name__ + ': ' + str(e)])
        results.append({'benchmark': bench, 'id': row['id'], 'schema_sha256': row['schema_sha256'], **verdict})
        if len(results) % 500 == 0 or len(results) >= 5000 and len(results) % 25 == 0:
            print('Inspected', len(results), 'cases;', bench, row['id'], flush=True)
    summary = {b: dict(Counter(r['status'] for r in results if r['benchmark'] == b)) for b in sorted({r['benchmark'] for r in results})}
    Path('/tmp/schema-design-audit/choice-interactions.json').write_text(json.dumps({'summary': summary, 'rows': results}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
