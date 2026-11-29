"""Cumulative feature-scope screen, not a compiler or satisfiability test."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .audit_composition_patterns import children
from .audit_conservative_conditionals import schemas

NUMERIC = {'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf'}
META = {'title', 'description', '$comment', 'default', 'examples', 'readOnly', 'writeOnly', 'deprecated'}


def ident(row):
    return row['benchmark'], row['id'], row['schema_sha256']


def load(name):
    return {ident(r): r for r in json.loads(Path('docs', name).read_text())['rows']}


def nodes(s, path='#'):
    if not isinstance(s, dict): return
    yield path, s
    for k, name, sub in children(s):
        yield from nodes(sub, path + '/' + k + ('/' + name if name else ''))


def unique_shape(s):
    if s is False: return 'candidate'
    if s is True: return 'general_object_uniqueness'
    if not isinstance(s, dict): return 'review_unique_item_shape'
    if 'enum' in s or 'const' in s: return 'candidate'
    if any(k in s for k in ['$ref', 'allOf', 'anyOf', 'oneOf', 'if', 'not']):
        return 'review_unique_item_shape'
    t = s.get('type')
    if t == 'string' or t == 'boolean' or t == 'null': return 'candidate'
    if t == 'object':
        if s.get('additionalProperties') is not False: return 'general_object_uniqueness'
        if set(s) - META - {'type', 'properties', 'required', 'additionalProperties'}:
            return 'general_object_uniqueness'
        # Only closed, required, independent primitive fields match the discussed
        # example. Other closed shapes remain review, not invented exclusions.
        props = s.get('properties', {})
        if set(s.get('required', [])) != set(props): return 'review_restricted_object_uniqueness'
        for v in props.values():
            if not isinstance(v, dict): return 'review_restricted_object_uniqueness'
            if 'enum' in v or 'const' in v: continue
            if v.get('type') in ('object', 'array'): return 'general_object_uniqueness'
            if v.get('type') not in ('string', 'number', 'integer', 'boolean', 'null'):
                return 'review_restricted_object_uniqueness'
            if set(v) - META - {'type', 'pattern', 'minLength', 'maxLength', 'format', *NUMERIC}:
                return 'review_restricted_object_uniqueness'
        return 'candidate'
    if t is None or isinstance(t, list) and 'object' in t:
        return 'general_object_uniqueness'
    return 'review_unique_item_shape'


def main():
    assert unique_shape({'enum': [{'a': 1}]}) == 'candidate'
    assert unique_shape({'type': 'string'}) == 'candidate'
    assert unique_shape({'type': 'object'}) == 'general_object_uniqueness'
    assert unique_shape({'type': 'object', 'properties': {'a': {'type': 'string'}},
                         'required': ['a'], 'additionalProperties': False}) == 'candidate'
    assert unique_shape({'$ref': '#/$defs/item'}) == 'review_unique_item_shape'
    assert len(list(nodes({'default': {'minimum': 1}, 'examples': [{'uniqueItems': True}]}))) == 1
    comp = load('choice_interactions.json')
    cond = load('conservative_conditionals_audit.json')
    keys = load('key_overlap_audit.json')
    rows = []
    for meta, s in schemas():
        assert hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest() == meta['schema_sha256']
        key = ident(meta); rejected, review, evidence = set(), set(), []
        def add(reason, path, reject=True):
            (rejected if reject else review).add(reason)
            evidence.append({'reason': reason, 'path': path})
        if comp[key]['status'] == 'reject': add('interacting_composition', '# (prior audit)')
        elif comp[key]['status'] != 'pass': add('composition_or_reference_review', '# (prior audit)', False)
        if cond[key]['screen'] == 'outside_shape': add('outside_conservative_conditionals', '# (prior audit)')
        if keys[key]['pattern_screen'] == 'reject': add('overlapping_patterns', '# (prior audit)')
        elif keys[key]['pattern_screen'] == 'review': add('pattern_overlap_review', '# (prior audit)', False)
        if keys[key]['property_overlap']: add('declared_key_pattern_overlap', '# (prior audit)')
        for path, node in nodes(s):
            if '$dynamicRef' in node: add('dynamic_ref', path)
            if '$recursiveRef' in node: add('legacy_recursive_ref_review', path, False)
            if node.get('uniqueItems') is True:
                category = unique_shape(node.get('items', True))
                if category != 'candidate': add(category, path, category == 'general_object_uniqueness')
                if 'prefixItems' in node or isinstance(node.get('items'), list):
                    add('tuple_uniqueness_review', path, False)
            patterns = ([node['pattern']] if isinstance(node.get('pattern'), str) else []) + list(node.get('patternProperties', {}))
            for pattern in patterns:
                # Conservative syntax screen. A backreference can sometimes denote
                # a regular language, so leave it review until dialect is selected.
                if re.search(r'\\[1-9]|\\k<|\(\?(?!:)', pattern):
                    add('regex_dialect_review', path, False)
            if 'contains' in node:
                pred = node['contains']
                if not isinstance(pred, bool) and not (isinstance(pred, dict) and
                    ('enum' in pred or 'const' in pred or set(pred) <= META | {'type', 'pattern', 'minLength', 'maxLength'})):
                    add('contains_domain_construction_review', path, False)
            for kw in ['unevaluatedProperties', 'unevaluatedItems', 'dependentSchemas', 'dependencies', 'dependentRequired']:
                if kw in node: add('unfinalized_' + kw, path, False)
            if 'not' in node:
                n = node['not']
                simple = isinstance(n, bool) or n == {} or isinstance(n, dict) and set(n) == {'required'} and len(n['required']) == 1
                if not simple: add('general_negation_review', path, False)
            if any('format-assertion' in k and v for k,v in node.get('$vocabulary', {}).items()):
                add('format_assertion_profile_review', path, False)
        rows.append({k: meta[k] for k in ['benchmark', 'id', 'schema_sha256']} |
                    {'status': 'excluded' if rejected else 'review' if review else 'candidate',
                     'exclusions': sorted(rejected), 'reviews': sorted(review), 'evidence': evidence})
    summary = {}
    for b in sorted({r['benchmark'] for r in rows}):
        rs = [r for r in rows if r['benchmark'] == b]
        summary[b] = {'total': len(rs), 'status': dict(Counter(r['status'] for r in rs)),
                      'exclusion_reasons': dict(Counter(k for r in rs for k in r['exclusions'])),
                      'review_reasons': dict(Counter(k for r in rs for k in r['reviews']))}
    Path('docs/cumulative_scope_audit.json').write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
