"""Inventory array keywords and local conjunctions, not a coverage certificate."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

from .audit_composition_patterns import children
from .audit_conservative_conditionals import schemas


def audit(root):
    issues = set()

    def resolve(s, seen=()):
        if not isinstance(s, dict) or '$ref' not in s:
            return s
        ref = s['$ref']
        if ref in seen:
            issues.add('recursive_ref'); return None
        if not (ref == '#' or ref.startswith('#/')):
            issues.add('external_or_anchor_ref'); return None
        # Classification only: do not silently discard assertion siblings.
        if set(s) - {'$ref', 'title', 'description', '$comment'}:
            issues.add('ref_siblings'); return None
        try:
            t = root
            for p in unquote(ref[2:]).split('/') if ref != '#' else []:
                p = p.replace('~1', '/').replace('~0', '~')
                t = t[int(p)] if isinstance(t, list) else t[p]
            return resolve(t, seen + (ref,))
        except (KeyError, IndexError, ValueError, TypeError):
            issues.add('unresolved_ref'); return None

    def kind(s):
        s = resolve(s)
        if s is None: return 'unresolved'
        if s is True: return 'unconstrained'
        if s is False: return 'empty'
        if not isinstance(s, dict): return 'tuple_or_unknown'
        if 'enum' in s or 'const' in s: return 'enum_or_const'
        if any(k in s for k in ['allOf', 'anyOf', 'oneOf', 'if', 'not']): return 'composition'
        t = s.get('type')
        if isinstance(t, list): return 'type_union'
        return t or ('object_shape' if 'properties' in s else 'unspecified')

    def conjuncts(s, path, active=()):
        if not isinstance(s, dict) or id(s) in active: return []
        active += (id(s),)
        found = [(path, s['contains'])] if 'contains' in s else []
        if '$ref' in s:
            t = resolve(s)
            if t is not None and t is not s:
                found += conjuncts(t, path + ' -> ' + s['$ref'], active)
        for i, c in enumerate(s.get('allOf', [])):
            found += conjuncts(c, path + '/allOf/' + str(i), active)
        return found

    records, groups = [], []

    def visit(s, path='#', parent_allof=False):
        if not isinstance(s, dict): return
        if path != '#' and ('$id' in s or 'id' in s): issues.add('embedded_resource_scope')
        if s.get('uniqueItems') is True:
            item = s.get('items', True)
            records.append({'keyword': 'uniqueItems', 'path': path, 'item_kind': kind(item),
                            'has_prefixItems': 'prefixItems' in s,
                            'item_schema': item})
        for k in ['contains', 'minContains', 'maxContains']:
            if k in s:
                rec = {'keyword': k, 'path': path}
                if k == 'contains':
                    rec.update(predicate_kind=kind(s[k]), predicate=s[k],
                               local_min=s.get('minContains', 1), local_max=s.get('maxContains'))
                else:
                    rec.update(value=s[k], sibling_contains='contains' in s)
                records.append(rec)
        if not parent_allof:
            cs = conjuncts(s, path)
            if len(cs) > 1:
                groups.append({'path': path, 'count': len(cs),
                               'predicates': [{'path': p, 'schema': v} for p, v in cs]})
        for key, name, sub in children(s):
            visit(sub, path + '/' + key + ('/' + name if name else ''), key == 'allOf')
    visit(root)
    return {'records': records, 'conjoined_contains_groups': groups, 'issues': sorted(issues)}


def self_test():
    x = {'allOf': [{'contains': {'const': 'red'}}, {'contains': {'enum': ['red', 'blue']}}]}
    assert audit(x)['conjoined_contains_groups'][0]['count'] == 2
    assert not audit({'anyOf': x['allOf']})['conjoined_contains_groups']
    assert not audit({'examples': [x]})['records']
    assert not audit({'uniqueItems': False})['records']
    assert len(audit({'contains': {'type': 'array', **x}})['conjoined_contains_groups']) == 1


def main():
    self_test()
    totals = Counter(); rows = []
    for meta, schema in schemas():
        assert hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() == meta['schema_sha256']
        totals[meta['benchmark']] += 1
        a = audit(schema)
        if a['records']:
            rows.append({'benchmark': meta['benchmark'], 'id': meta['id'],
                         'schema_sha256': meta['schema_sha256'],
                         'prior_reference_review': meta['unresolved_reference'] == 'True' or meta['recursive_reference'] == 'True', **a})
    summary = {}
    for b, total in totals.items():
        rs = [r for r in rows if r['benchmark'] == b]
        summary[b] = {'total': total, **{k: sum(any(x['keyword'] == k for x in r['records']) for r in rs) for k in ['uniqueItems', 'contains', 'minContains', 'maxContains']},
                      'schemas_with_conjoined_contains': sum(bool(r['conjoined_contains_groups']) for r in rs),
                      'unique_item_declarations': dict(Counter(x['item_kind'] for r in rs for x in r['records'] if x['keyword'] == 'uniqueItems')),
                      'contains_predicates': dict(Counter(x['predicate_kind'] for r in rs for x in r['records'] if x['keyword'] == 'contains'))}
    Path('docs/array_constraints_audit.json').write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
