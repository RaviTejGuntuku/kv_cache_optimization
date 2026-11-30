"""Outcome-blind provisional selection; run with project jsonschema environment.

Downloads only pinned source snapshots; no model calls, schema edits or compiler
acceptance filtering. Reference occurrence checks are triage, not semantic scoring.
"""
import collections
import decimal
import hashlib
import json
from pathlib import Path
import re
import ssl
import urllib.request
import unicodedata

import certifi
from jsonschema import Draft202012Validator, validators

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BENCH_REV = '7962b0947f7d96eb3a0e6b9b928d939c7f3061a6'
MD_REV = '0435570007cd6f06b2775021d23d8547e2eb6e3a'
LLM_REV = '888c33f8dd94e0c503399fd478a763c772ca0d6a'
SOB_REV = 'c118e38abdef6a8e1beba183405c70b28ff7d5a8'


def exact_multiple(validator, divisor, value, schema):
    if validator.is_type(value, 'number'):
        a, b = decimal.Decimal(str(value)), decimal.Decimal(str(divisor))
        if a % b:
            from jsonschema import ValidationError
            yield ValidationError(f'{value} is not an exact multiple of {divisor}')


Validator = validators.extend(Draft202012Validator, {'multipleOf': exact_multiple})


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def parse(value):
    return json.loads(value) if isinstance(value, str) else value


def fetch(dataset, revision, filename):
    url = f'https://huggingface.co/datasets/{dataset}/resolve/{revision}/{filename}'
    cache = Path('/tmp') / ('feature-extraction-' + hashlib.sha256(url.encode()).hexdigest())
    if not cache.exists():
        cache.write_bytes(urllib.request.urlopen(url, context=ssl.create_default_context(
            cafile=certifi.where())).read())
    data = cache.read_bytes()
    return data, {'dataset': dataset, 'revision': revision, 'file': filename,
                  'url': url, 'file_sha256': hashlib.sha256(data).hexdigest()}


def pointer(path):
    return ''.join('/' + str(x).replace('~', '~0').replace('/', '~1') for x in path)


def active_features(schema, value):
    """Visit only reference-instantiated schemas; branch selection uses validation.

    These are activated constraint locations, not mutation-proven enforcement.
    """
    root_validator = Validator(schema)
    events = []
    def visit(s, v, sp=(), ip=(), refs=()):
        if not isinstance(s, dict):
            return
        def event(tag, keyword):
            events.append({'feature': tag, 'schema_pointer': pointer(sp + (keyword,)),
                           'instance_pointer': pointer(ip)})
        if '$ref' in s:
            ref = s['$ref']
            if ref.startswith('#/') and ref not in refs:
                target = schema
                try:
                    rp = tuple(x.replace('~1', '/').replace('~0', '~') for x in ref[2:].split('/'))
                    for x in rp:
                        target = target[x]
                    event('static_local_ref', '$ref')
                    visit(target, v, rp, ip, refs + (ref,))
                except (KeyError, TypeError):
                    pass
        for keyword in ('type', 'enum', 'const'):
            if keyword in s:
                event(keyword, keyword)
        if isinstance(v, str):
            for k in ('pattern', 'minLength', 'maxLength'):
                if k in s:
                    event(k, k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            for k in ('minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf'):
                if k in s:
                    event(k, k)
        if isinstance(v, dict):
            for k in ('required', 'minProperties', 'maxProperties', 'dependentRequired'):
                if s.get(k):
                    event(k, k)
            if s.get('additionalProperties') is False:
                event('closed_object', 'additionalProperties')
            if v and 'propertyNames' in s:
                event('propertyNames', 'propertyNames')
            for key, val in v.items():
                matched = False
                if key in s.get('properties', {}):
                    visit(s['properties'][key], val, sp + ('properties', key), ip + (key,), refs)
                    matched = True
                for pattern, child in s.get('patternProperties', {}).items():
                    if re.search(pattern, key):
                        event('patternProperties', 'patternProperties')
                        visit(child, val, sp + ('patternProperties', pattern), ip + (key,), refs)
                        matched = True
                if not matched and isinstance(s.get('additionalProperties'), dict):
                    event('typed_additionalProperties', 'additionalProperties')
                    visit(s['additionalProperties'], val, sp + ('additionalProperties',), ip + (key,), refs)
        if isinstance(v, list):
            for k in ('minItems', 'maxItems'):
                if k in s:
                    event(k, k)
            if s.get('uniqueItems') and v:
                event('uniqueItems_' + ('records' if isinstance(v[0], dict) else 'scalars'), 'uniqueItems')
            prefix = s.get('prefixItems', [])
            if prefix and v:
                event('prefixItems', 'prefixItems')
            for i, val in enumerate(v):
                child = prefix[i] if i < len(prefix) else s.get('items', {})
                cp = ('prefixItems', i) if i < len(prefix) else ('items',)
                visit(child, val, sp + cp, ip + (i,), refs)
            if 'contains' in s:
                event('contains', 'contains')
                for k in ('minContains', 'maxContains'):
                    if k in s:
                        event(k, k)
        if 'if' in s:
            outcome = root_validator.evolve(schema=s['if']).is_valid(v)
            event('conditional_' + ('then' if outcome else 'else'), 'if')
            branch = 'then' if outcome else 'else'
            visit(s.get(branch), v, sp + (branch,), ip, refs)
        for k in ('allOf', 'anyOf', 'oneOf'):
            if k in s:
                event(k, k)
                for i, child in enumerate(s[k]):
                    if k == 'allOf' or root_validator.evolve(schema=child).is_valid(v):
                        visit(child, v, sp + (k, i), ip, refs)
        if 'not' in s:
            event('not', 'not')
    visit(schema, value)
    return events


def source_triage(source, value, schema):
    """Never infer correctness from substring hits or from a reference itself."""
    # Embedded schema enum/bound values are instructions, never factual evidence.
    decoder = json.JSONDecoder()
    spans = []
    for match in re.finditer(r'\{', source):
        try:
            parsed, length = decoder.raw_decode(source[match.start():])
            if parsed == schema:
                spans.append((match.start(), match.start() + length))
        except (ValueError, RecursionError):
            pass
    evidence = source
    for start, end in reversed(spans):
        evidence = evidence[:start] + '[schema omitted from evidence audit]' + evidence[end:]
    text = unicodedata.normalize('NFKC', evidence).casefold()
    leaves = []
    def visit(v, p=()):
        if isinstance(v, dict):
            for k, x in v.items():
                visit(x, p + (k,))
        elif isinstance(v, list):
            for i, x in enumerate(v):
                visit(x, p + (i,))
        else:
            literal = str(v) if not isinstance(v, bool) and v is not None else None
            normalized = unicodedata.normalize('NFKC', literal).casefold() if literal else ''
            pos = text.find(normalized) if normalized else -1
            leaves.append({'instance_pointer': pointer(p),
                           'literal_occurrence': pos >= 0,
                           'source_excerpt': text[max(0, pos - 45):pos + len(normalized) + 45] if pos >= 0 else None})
    visit(value)
    return {'status': 'provisional_source_review_required',
            'method': 'Literal occurrence triage only; booleans/null, normalization, arithmetic and paraphrase require source-based review. A hit is not proof; a miss is not a factual error.',
            'embedded_schema_spans_excluded_from_evidence': len(spans),
            'leaf_count': len(leaves), 'literal_hits': sum(x['literal_occurrence'] for x in leaves),
            'leaves': leaves}


def main():
    old = json.loads((ROOT / 'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
    old_ids = {x['upstream_id'] for x in old}
    old_schemas = {digest(x['schema']) for x in old}
    pool, excluded = [], []
    snapshots = []
    def add(record, source, schema, reference, identity, suite, provenance, license_name, raw_line=None):
        schema, reference = parse(schema), parse(reference)
        if identity in old_ids or digest(schema) in old_schemas:
            return
        if suite == 'benchson_train' and identity in {'o89629', 'o20272'}:
            excluded.append({'suite': suite, 'upstream_id': identity,
                             'reason': 'manual_source_conflict',
                             'detail': ('Description enables wifi; reference wifi=false.' if identity == 'o89629'
                                        else 'Source says bulk requests disabled but explicitly nobulk=false; conflicting instructions.')})
            return
        reason = None
        try:
            dialect = schema.get('$schema') if isinstance(schema, dict) else None
            if dialect and '2020-12' not in dialect:
                reason = 'explicit_other_dialect'
            else:
                Draft202012Validator.check_schema(schema)
                if not Validator(schema).is_valid(reference):
                    reason = 'reference_schema_invalid'
        except Exception as error:
            reason = type(error).__name__
        if reason:
            excluded.append({'suite': suite, 'upstream_id': identity, 'reason': reason})
            return
        try:
            activation = active_features(schema, reference)
        except Exception as error:
            excluded.append({'suite': suite, 'upstream_id': identity, 'reason': 'activation_error:' + type(error).__name__})
            return
        pool.append({'id': suite + '-' + identity, 'upstream_id': identity, 'suite': suite,
                     'status': 'PROVISIONAL_NOT_FOR_EVALUATION', 'input_text': source,
                     'schema': schema, 'reference': reference, 'upstream_record': record,
                     'original_record_line': raw_line, 'provenance': {**provenance, 'license': license_name},
                     'schema_sha256': digest(schema), 'input_sha256': hashlib.sha256(source.encode()).hexdigest(),
                     'upstream_record_sha256': digest(record), 'active_constraints': activation,
                     'active_feature_tags': sorted({x['feature'] for x in activation}),
                     'source_audit': source_triage(source, reference, schema),
                     'compiler_status': 'not_run', 'semantic_rubric_status': 'not_frozen',
                     'prior_exposure': 'New ID and schema relative to old60; no claim of model-training holdout'})
    for ds, rev, f, suite, license_name in [
        ('aviv1ron1/Benchson', BENCH_REV, 'create/train.jsonl', 'benchson_train', 'MIT'),
        ('mdonigian/json-schema-compliance-benchmark', MD_REV, 'json_schema_compliance.jsonl', 'mdonigian', 'Apache-2.0')]:
        b, provenance = fetch(ds, rev, f)
        snapshots.append(provenance)
        for line in b.decode().splitlines():
            r = json.loads(line)
            if suite == 'mdonigian':
                if r['style'] != 'extraction':
                    continue
                add(r, r['prompt'], r['schema'], r['reference_output'], r['id'], suite, provenance, license_name, line)
            else:
                add(r, r['description'], r['schema'], r['reference_json'], r['name'], suite, provenance, license_name, line)
    b, schema_provenance = fetch('HTW-KI-Werkstatt/LlmStructBench2', LLM_REV, 'schemas.jsonl')
    snapshots.append(schema_provenance)
    llm_schemas = {r['scenario']: r['json_schema'] for r in map(json.loads, b.decode().splitlines())}
    for scenario in ('borrowed_item_reminder', 'shift_swap', 'permissions_change', 'visitor_access_notification'):
        b, provenance = fetch('HTW-KI-Werkstatt/LlmStructBench2', LLM_REV, f'data/{scenario}.jsonl')
        snapshots.append(provenance)
        # Original longest clean source variant, one fixed object per scenario;
        # source text length is not a predicted performance/win ranking.
        rows = [json.loads(x) for x in b.decode().splitlines()]
        variants = [r for r in rows if r['formatting'] == 'clean']
        first_object = sorted({r['object_id'] for r in variants})[0]
        r = max((r for r in variants if r['object_id'] == first_object), key=lambda x: len(x['email_text']))
        add(r, r['email_text'], llm_schemas[scenario], r['ground_truth'], r['id'], 'llmstructbench2',
            {**provenance, 'schema_source': schema_provenance}, 'CC-BY-4.0')
    import pyarrow.parquet as pq
    import pyarrow as pa
    b, provenance = fetch('interfaze-ai/sob', SOB_REV, 'data/test-00000-of-00001.parquet')
    snapshots.append(provenance)
    rows = pq.read_table(pa.BufferReader(b)).to_pylist()
    # Four deterministic source-QA controls, not evidence of advanced schemas.
    for r in sorted(rows, key=lambda x: x['record_id']):
        if r['record_id'] == '000bbd8bb3a616bd2cf563263b428a42fee526881d28af89d0e711b6839a42f9':
            excluded.append({'suite':'sob_text','upstream_id':r['record_id'],
                             'reason':'manual_source_ambiguity_unstated_run_end_year_clipping'})
            continue
        before = len(pool)
        add(r, r['context'] + '\n\n' + r['question'], r['json_schema'], r['ground_truth'], r['record_id'],
            'sob_text', {**provenance, 'input_assembly': 'Original context + two newlines + original question'},
            'MIT benchmark; underlying HotpotQA CC-BY-SA-4.0')
        if sum(x['suite'] == 'sob_text' for x in pool) == 4:
            break
    selected, seen = [], set()
    quotas = {'benchson_train': 40, 'mdonigian': 12, 'llmstructbench2': 4, 'sob_text': 4}
    family_counts = collections.Counter()
    for suite, quota in quotas.items():
        eligible = [x for x in pool if x['suite'] == suite]
        for _ in range(quota):
            eligible = [x for x in eligible if x['schema_sha256'] not in {t['schema_sha256'] for t in selected}]
            if not eligible:
                raise ValueError(f'Insufficient distinct-schema candidates for {suite}')
            def rank(t):
                tags = set(t['active_feature_tags']) - {'type', 'required'}
                family = t['upstream_record'].get('category', t['upstream_id'].split('_')[0])
                return (-len(tags - seen), family_counts[(suite, family)], -len(tags), t['id'])
            t = sorted(eligible, key=rank)[0]
            selected.append(t)
            eligible.remove(t)
            seen.update(t['active_feature_tags'])
            family_counts[(suite, t['upstream_record'].get('category', t['upstream_id'].split('_')[0]))] += 1
            t['selection_reason'] = 'Fixed source quota; greedy activated-feature coverage, source-family diversity, feature breadth, stable ID. No measured outcomes, latency or compiler acceptance input.'
    replacements = json.loads((HERE/'source_replacements.json').read_text())['replacements']
    pool_by_id = {t['id']:t for t in pool}
    for change in replacements:
        for index, task in enumerate(selected):
            if task['id'] == change['removed_id']:
                selected[index] = pool_by_id[change['replacement_id']]
                selected[index]['selection_reason'] = change['reason']
                excluded.append({'suite':task['suite'],'upstream_id':task['upstream_id'],
                                 'reason':'source_review_replacement','detail':change['reason']})
    for change in json.loads((HERE/'policy_replacements.json').read_text())['replacements']:
        for index, task in enumerate(selected):
            if task['id'] == change['removed_id']:
                selected[index] = pool_by_id[change['replacement_id']]
                selected[index]['selection_reason'] = change['reason']
    assert len({t['id'] for t in selected}) == 60
    reviewed = {r['id']:r for r in json.loads((HERE/'reviewed_rubrics.json').read_text())['rubrics']}
    compiled = {r['id']:r for r in json.loads((HERE/'compiler_acceptance.json').read_text())['results']}
    for task in selected:
        rubric = reviewed.get(task['id'], {})
        if rubric.get('input_sha256') == task['input_sha256'] and rubric.get('schema_sha256') == task['schema_sha256']:
            task['semantic_rubric_status'] = 'source_reviewed_with_explicit_dispositions; executable_scorer_pending'
        result = compiled.get(task['id'], {})
        if result.get('schema_sha256') == task['schema_sha256']:
            task['compiler_status'] = result['status'] + '; fixed_snapshot_not_runtime'
    counts = collections.Counter(k for t in selected for k in t['active_feature_tags'])
    result = {'version': 'feature-extraction60-candidate-v0', 'status': 'PROVISIONAL_NOT_FROZEN',
              'task_count': len(selected), 'old60_unchanged': True,
              'selection': '40 Benchson create/train +12 new mdonigian extraction-style +4 LlmStructBench2 emails +4 SOB source-grounded QA controls',
              'coverage_warning': 'Activated means present on supplied reference path, not complete mutation/runtime coverage. See fixed compiler audit and reviewed source rubrics. No full-feature claim.',
              'source_snapshots': snapshots, 'active_feature_task_counts': dict(sorted(counts.items())),
              'missing_feature_families': ['dependentRequired', 'contains', 'minContains', 'maxContains', 'propertyNames', 'prefixItems', 'proven_recursive_ref', 'unevaluatedProperties', 'unevaluatedItems'],
              'tasks': selected}
    (HERE / 'tasks.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    (HERE / 'excluded.json').write_text(json.dumps(excluded, indent=2) + '\n')
    (HERE / 'coverage.json').write_text(json.dumps({'counts': result['active_feature_task_counts'],
        'missing': result['missing_feature_families'], 'tasks': [{k: t[k] for k in ['id', 'suite', 'active_feature_tags']} for t in selected]}, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'selected': len(selected), 'sources': dict(collections.Counter(t['suite'] for t in selected)), 'features': dict(counts), 'excluded': len(excluded)}, indent=2))


if __name__ == '__main__':
    main()
