"""Syntactic coverage screen for the proposed conservative conditional fragment.

This is not a compiler acceptance test. It scans explicit schema locations,
including definitions, and does not establish branch feasibility or resolve refs.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .audit_composition_patterns import children

ANNOTATIONS = {'title', 'description', '$comment', 'default', 'examples',
               'readOnly', 'writeOnly', 'deprecated'}


def bare(s):
    return {k: v for k, v in s.items() if k not in ANNOTATIONS} if isinstance(s, dict) else s


def listed(s):
    s = bare(s)
    if not isinstance(s, dict) or set(s) - {'const', 'enum', 'type'}:
        return False
    values = [s['const']] if 'const' in s else s.get('enum', [])
    return bool(values) and all(not isinstance(v, (list, dict)) for v in values)


def consequence(s):
    """Return affected field names, or None for unsupported consequence syntax."""
    if isinstance(s, bool):
        return set()
    s = bare(s)
    if not isinstance(s, dict) or set(s) - {'required', 'properties', 'not'}:
        return None
    affected = set(s.get('required', []))
    for name, sub in s.get('properties', {}).items():
        if not listed(sub):
            return None
        affected.add(name)
    if 'not' in s:
        neg = bare(s['not'])
        if not isinstance(neg, dict) or set(neg) != {'required'} or len(neg['required']) != 1:
            return None
        affected.update(neg['required'])
    return affected


def group_context(s, inherited):
    """Collect only plain conjunctive declarations, not conditional/union facts."""
    required, props = set(inherited[0]), dict(inherited[1])
    if isinstance(s, dict):
        if isinstance(s.get('required'), list):
            required.update(s['required'])
        props.update(s.get('properties', {}))
        for sub in s.get('allOf', []):
            if isinstance(sub, dict):
                if isinstance(sub.get('required'), list):
                    required.update(sub['required'])
                props.update(sub.get('properties', {}))
    return required, props


def audit(schema):
    found = []

    def visit(s, path='#', base='#', context=(set(), {})):
        if not isinstance(s, dict):
            return
        context = group_context(s, context)
        if 'if' in s:
            issues, control = [], None
            guard = bare(s['if'])
            if not isinstance(guard, dict) or set(guard) - {'properties', 'required'} or len(guard.get('properties', {})) != 1:
                issues.append('guard_not_single_field_const_or_enum')
            else:
                control, predicate = next(iter(guard['properties'].items()))
                if not listed(predicate) or set(guard.get('required', [])) - {control}:
                    issues.append('guard_not_single_field_const_or_enum')
                if control not in context[0]:
                    issues.append('controller_not_unconditionally_required')
                domain = bare(context[1].get(control, {}))
                if not isinstance(domain, dict) or not (listed(domain) or domain == {'type': 'boolean'}):
                    issues.append('controller_domain_not_explicit_finite')
            affected = set()
            for key in ['then', 'else']:
                targets = consequence(s.get(key, True))
                if targets is None:
                    issues.append('unsupported_' + key + '_consequence')
                else:
                    affected.update(targets)
            if control in affected:
                issues.append('consequence_changes_controller')
            found.append(dict(path=path, base=base, controller=control,
                              affected=sorted(affected), reasons=issues))
        for key, name, sub in children(s):
            childpath = path + '/' + key + ('/' + name if name else '')
            same = key in {'allOf', 'anyOf', 'oneOf', 'if', 'then', 'else', 'not', 'dependentSchemas', 'dependencies'}
            visit(sub, childpath, base if same else childpath,
                  context if same else (set(), {}))

    visit(schema)
    bybase = defaultdict(list)
    for f in found:
        bybase[f['base']].append(f)
    for group in bybase.values():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if (set(a['affected']) & (set(b['affected']) | {b['controller']}) or
                        set(b['affected']) & {a['controller']}):
                    a['reasons'].append('conditional_groups_share_targets_or_chain')
                    b['reasons'].append('conditional_groups_share_targets_or_chain')
    reasons = sorted({r for f in found for r in f['reasons']})
    return dict(screen='no_explicit_if' if not found else 'outside_shape' if reasons else 'candidate_shape',
                conditional_count=len(found), reasons=reasons, conditions=found)


def schemas(*, include_archived=False):
    from .draft202012_scope import classify
    import pyarrow.parquet as pq
    loaded = {}
    for row in csv.DictReader(open('docs/composition_patterns.csv')):
        src, bench = row['source'], row['benchmark']
        if bench == 'SchemaBench-Complex-subset':
            schema = json.loads(Path('experiments/data/schema-benchmark-selection-cache/schemabench', src + '.json').read_text())
        elif bench == 'JSONSchemaBench-test':
            if src not in loaded:
                loaded[src] = {}
                for r in pq.read_table(src).to_pylist():
                    decoded = r['json_schema']
                    while isinstance(decoded, str):
                        decoded = json.loads(decoded)
                    digest = hashlib.sha256(json.dumps(decoded, sort_keys=True).encode()).hexdigest()
                    loaded[src][str(r['unique_id']), digest] = decoded
            schema = loaded[src][row['id'].split('/', 1)[1], row['schema_sha256']]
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
        if include_archived or classify(schema)['active']:
            yield row, schema


def self_test():
    base = {'type': 'object', 'required': ['kind'], 'properties': {'kind': {'enum': ['a', 'b']}}}
    c = {'if': {'properties': {'kind': {'const': 'a'}}}, 'then': {'required': ['detail']}}
    assert audit({**base, **c})['screen'] == 'candidate_shape'
    assert audit({**base, 'required': [], **c})['screen'] == 'outside_shape'
    assert audit({**base, **c, 'then': {'not': {'required': ['x', 'y']}}})['screen'] == 'outside_shape'
    assert audit({**base, **c, 'then': {'properties': {'kind': {'const': 'b'}}}})['screen'] == 'outside_shape'
    assert audit({**base, 'allOf': [c, c]})['screen'] == 'outside_shape'
    assert audit({'examples': [c]})['screen'] == 'no_explicit_if'
    assert audit({**base, 'then': False})['screen'] == 'no_explicit_if'


def main():
    self_test()
    results, examples = [], []
    for row, schema in schemas():
        observed_hash = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
        if observed_hash != row['schema_sha256']:
            raise ValueError('Input changed since prior audit: ' + row['id'])
        result = dict(benchmark=row['benchmark'], id=row['id'], source=row['source'],
                      schema_sha256=observed_hash,
                      reference_review=row['recursive_reference'] == 'True' or row['unresolved_reference'] == 'True',
                      **audit(schema))
        results.append(result)
        if (row['id'] in {'eval-257', 'eval-276', 'eval-302', 'eval-064', 'Github_medium/o58453', 'anywork-ac-1.0', 'HC-IPPM_safe-inputs_schema.json'}):
            examples.append({**result, 'schema': schema})
    summary = {b: dict(Counter(r['screen'] for r in results if r['benchmark'] == b)) for b in sorted({r['benchmark'] for r in results})}
    output = {'date': '2026-11-24', 'method': 'Explicit-location syntax screen, including definitions; not compiler acceptance. References not expanded, branch feasibility and other keyword interactions not checked.',
              'summary': summary, 'rows': results}
    Path('docs/conservative_conditionals_audit.json').write_text(json.dumps(output, indent=2) + '\n')
    Path('docs/conservative_conditional_examples.json').write_text(json.dumps(examples, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
