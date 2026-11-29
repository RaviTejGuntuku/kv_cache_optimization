"""Local key-rule screen; not a compiler acceptance or reference-expansion audit.

Run with interegular==0.3.3 on PYTHONPATH and Node available for JS witnesses.
Unsupported regex syntax is unknown, never assumed disjoint.
"""
import hashlib
import itertools
import json
import re
from re import _parser, _constants
import signal
import subprocess
from collections import Counter
from functools import lru_cache
from pathlib import Path

import interegular

from .audit_composition_patterns import children
from .audit_conservative_conditionals import schemas


def search_expression(pattern):
    # Split only top-level alternatives; anchors inside groups require review.
    parts, start, depth, bracket, escape = [], 0, 0, False, False
    for i, ch in enumerate(pattern):
        if escape:
            escape = False
            continue
        if ch == '\\':
            escape = True
            continue
        if ch == '[': bracket = True
        elif ch == ']': bracket = False
        elif not bracket:
            if ch == '(': depth += 1
            elif ch == ')': depth -= 1
            elif ch == '|' and depth == 0:
                parts.append(pattern[start:i]); start = i + 1
    parts.append(pattern[start:])
    out = []
    for part in parts:
        left = part.startswith('^')
        right = part.endswith('$') and not re.search(r'(?<!\\)(?:\\\\)*\\\$$', part)
        if left: part = part[1:]
        if right: part = part[:-1]
        # Allow only plain grouping/noncapturing grouping, not flags/lookarounds.
        if re.search(r'\(\?(?!:)', part): raise ValueError('extended_group')
        out.append(('' if left else '[\\s\\S]*') + '(?:' + part + ')' + ('' if right else '[\\s\\S]*'))
    return '|'.join('(?:' + p + ')' for p in out)


@lru_cache(None)
def fsm(pattern):
    if len(pattern) > 150:
        raise ValueError('long_regex_needs_separate_review_not_a_support_decision')
    return interegular.parse_pattern(search_expression(pattern)).to_fsm()


@lru_cache(None)
def overlap(a, b):
    def initial_literal(p):
        parsed = _parser.parse(p, 0)
        if parsed.state.flags & (re.I | re.M): return ''
        ts = list(parsed)
        if not ts or ts[0] != (_constants.AT, _constants.AT_BEGINNING): return ''
        def prefix(tokens):
            value = ''
            for op, arg in tokens:
                if op == _constants.LITERAL: value += chr(arg)
                elif op == _constants.SUBPATTERN and not arg[1] and not arg[2]:
                    sub, complete = prefix(arg[3]); value += sub
                    if not complete: return value, False
                else: return value, False
            return value, True
        return prefix(ts[1:])[0]
    try:
        pa, pb = initial_literal(a), initial_literal(b)
        if pa and pb and not pa.startswith(pb) and not pb.startswith(pa):
            return {'result': 'disjoint', 'proof': 'incompatible_anchored_literal_prefixes'}
    except re.error:
        pass
    # Cheap witness discovery is sound only after the Node verification below;
    # failure to find a candidate never establishes disjointness.
    try:
        literals = re.findall(r'[A-Za-z_][A-Za-z_0-9-]*', a + '|' + b)
        candidates = ['', 'x-a', 'x-en', 'en', 'foo', 'user_name', *literals]
        candidates += [x + y for x in literals for y in literals]
        for key in candidates:
            if re.search(a, key) and re.search(b, key):
                return {'result': 'overlap', 'key': key}
    except re.error:
        pass
    def expired(*_):
        raise TimeoutError('audit_analysis_limit_not_a_support_decision')
    old = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 2)
    try:
        common = fsm(a).intersection(fsm(b))
        if common.empty(): return {'result': 'disjoint'}
        chars = next(common.strings())
        # Interegular's symbolic "anything_else" needs a concrete representative.
        excluded = set(common.alphabet)
        other = next(chr(i) for i in range(1, 0x10000) if chr(i) not in excluded)
        key = ''.join(c if isinstance(c, str) else other for c in chars)
        return {'result': 'overlap', 'key': key}
    except (ValueError, NotImplementedError, interegular.Unsupported, TimeoutError) as e:
        return {'result': 'unknown', 'reason': str(e)}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def audit(schema):
    nodes = []
    def visit(s, path='#'):
        if not isinstance(s, dict): return
        pats = s.get('patternProperties', {})
        if pats:
            pairs = [{'a': a, 'b': b, **overlap(a, b)} for a, b in itertools.combinations(pats, 2)]
            nodes.append({'path': path, 'patterns': list(pats), 'properties': list(s.get('properties', {})),
                          'pairs': pairs, 'schema_fragment': {k: s[k] for k in ['type', 'properties', 'patternProperties', 'propertyNames', 'required', 'additionalProperties'] if k in s}})
        for key, name, sub in children(s):
            visit(sub, path + '/' + key + ('/' + name if name else ''))
    visit(schema)
    return nodes


def main():
    assert overlap('^user_', '_name$')['result'] == 'overlap'
    assert overlap('^S_', '^I_')['result'] == 'disjoint'
    assert overlap('health', 'life')['result'] == 'overlap'
    assert overlap('^a$|^b$', '^b$')['result'] == 'overlap'
    assert overlap('^(title_[a-z]+)$', '^(description_[a-z]+)$')['result'] == 'disjoint'
    assert overlap('^((title)\\|(append))?$', '^((category)\\|(append))?$')['key'] == ''
    rows, checks = [], []
    for meta, schema in schemas():
        assert hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() == meta['schema_sha256']
        nodes = audit(schema)
        rows.append({k: meta[k] for k in ['benchmark', 'id', 'schema_sha256'] } | {'nodes': nodes})
        for node in nodes:
            for pair in node['pairs']:
                if pair['result'] == 'overlap':
                    checks.append([pair['a'], pair['key']]); checks.append([pair['b'], pair['key']])
            for pat in node['patterns']:
                for key in node['properties']: checks.append([pat, key])
    js = '''const fs=require('fs'); const xs=JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(xs.map(([p,k])=>{try{return new RegExp(p).test(k)}catch(e){return null}})));'''
    answers = json.loads(subprocess.run(['node', '-e', js], input=json.dumps(checks), text=True, capture_output=True, check=True).stdout)
    results = dict(zip(map(tuple, checks), answers))
    for r in rows:
        for n in r['nodes']:
            for p in n['pairs']:
                if p['result'] == 'overlap' and not all(results[x, p['key']] is True for x in [p['a'], p['b']]):
                    p['result'] = 'unknown'; p['reason'] = 'JS witness mismatch'
            n['property_matches'] = [{'pattern': p, 'key': k} for p in n['patterns'] for k in n['properties'] if results[p, k] is True]
            n['invalid_property_patterns'] = [p for p in n['patterns'] if any(results[p, k] is None for k in n['properties'])]
        pairs = [p for n in r['nodes'] for p in n['pairs']]
        r['pattern_screen'] = 'reject' if any(p['result'] == 'overlap' for p in pairs) else 'review' if any(p['result'] == 'unknown' for p in pairs) else 'pass'
        r['property_overlap'] = any(n['property_matches'] for n in r['nodes'])
    summary = {}
    for b in sorted({r['benchmark'] for r in rows}):
        rs = [r for r in rows if r['benchmark'] == b]
        summary[b] = {'total': len(rs), 'with_patterns': sum(bool(r['nodes']) for r in rs),
                      **dict(Counter(r['pattern_screen'] for r in rs)),
                      'property_overlap': sum(r['property_overlap'] for r in rs),
                      'either_overlap': sum(r['property_overlap'] or r['pattern_screen'] == 'reject' for r in rs)}
    def identity(row):
        return row['benchmark'], row['id'], row['schema_sha256']
    prior = {identity(r): r for r in json.loads(Path('docs/choice_interactions.json').read_text())['rows']}
    conditions = {identity(r): r for r in json.loads(Path('docs/conservative_conditionals_audit.json').read_text())['rows']}
    combined = {}
    for r in rows:
        c, d = prior[identity(r)], conditions[identity(r)]
        if r['property_overlap'] or r['pattern_screen'] == 'reject' or c['status'] == 'reject' or d['screen'] == 'outside_shape':
            status = 'reject'
        elif c['status'] != 'pass' or r['pattern_screen'] == 'review':
            status = 'review'
        else:
            status = 'pass'
        r['combined_three_screen_status'] = status
        combined.setdefault(r['benchmark'], Counter())[status] += 1
    Path('docs/key_overlap_audit.json').write_text(json.dumps({'summary': summary, 'combined_three_screens': combined, 'rows': rows}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
