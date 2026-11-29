"""CPU compilation and matcher audit; never equate compilation with schema support."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from jsonschema.validators import validator_for

from .schema_stress_protocol import compiler_schema, parse_json


SPEC = Path('experiments/specs/20261108__schema_stress_24')
RUN = Path('experiments/results/20261109T091632Z__schema_stress_full')


def rewrite_backreferences(schema):
    """Expand only this suite's finite literal capture/backreference patterns."""
    result = copy.deepcopy(schema)
    edits = []

    def visit(node, path):
        if isinstance(node, dict):
            pattern = node.get('pattern')
            if isinstance(pattern, str):
                match = re.fullmatch(r'\^%\(([a-z|]+)\)%\.\+%\\1%\$', pattern)
                if match:
                    replacement = '^(' + '|'.join(
                        '%' + name + '%.+%' + name + '%'
                        for name in match[1].split('|')) + ')$'
                    node['pattern'] = replacement
                    edits.append(dict(path=path + ['pattern'], before=pattern, after=replacement))
            for key, value in node.items():
                visit(value, path + [key])
        elif isinstance(node, list):
            for index, value in enumerate(node):
                visit(value, path + [index])

    visit(result, [])
    return result, edits


def compile_grammar(schema):
    import xgrammar as xgr
    # UTF-8 byte vocabulary isolates grammar behavior from model/tokenizer assets.
    info = xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b'<eos>'],
                             stop_token_ids=[256])
    compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
    grammar = xgr.Grammar.from_json_schema(schema, strict_mode=False, any_order=False)
    return compiler.compile_grammar(grammar), str(grammar)


def accepts(compiled, text):
    import xgrammar as xgr
    matcher = xgr.GrammarMatcher(compiled)
    prefix = matcher.accept_string(text)
    complete = prefix and matcher.is_completed()
    return dict(prefix_accepted=prefix, complete=complete,
                eos_accepted=bool(complete and matcher.accept_token(256)))


def replay_masks(compiled, text, *, tokens=None, vocab_size=257):
    """Check the actual next-token bitmask and accept_token, through EOS, on CPU."""
    import xgrammar as xgr
    matcher = xgr.GrammarMatcher(compiled)
    mask = xgr.allocate_token_bitmask(1, vocab_size)
    if tokens is None:
        tokens = [*text.encode('utf-8'), 256]
    for offset, token in enumerate(tokens):
        matcher.fill_next_token_bitmask(mask)
        word = int(mask[0, token // 32].item())
        if not ((word >> (token % 32)) & 1):
            return dict(allowed_through_eos=False, blocked_offset=offset, token=token)
        if not matcher.accept_token(token):
            raise AssertionError('Mask/accept_token disagree')
    return dict(allowed_through_eos=True)


def order_instance(value, nodes, root):
    """Try schema property order without changing JSON values or property names."""
    expanded = []
    pending = list(nodes)
    seen = set()
    while pending:
        node = pending.pop(0)
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        expanded.append(node)
        ref = node.get('$ref', '')
        if ref.startswith('#/'):
            target = root
            for part in ref[2:].split('/'):
                key = part.replace('~1', '/').replace('~0', '~')
                target = target[int(key)] if isinstance(target, list) else target[key]
            pending.append(target)
        for key in ['allOf', 'anyOf', 'oneOf']:
            pending.extend(node.get(key, []))
        pending.extend(node[key] for key in ['then', 'else'] if key in node)
    if isinstance(value, dict):
        keys = list(dict.fromkeys(key for node in expanded for key in node.get('properties', {})))
        keys += [key for key in value if key not in keys]
        result = {}
        for key in keys:
            if key not in value:
                continue
            children = []
            for node in expanded:
                if key in node.get('properties', {}):
                    children.append(node['properties'][key])
                children.extend(sub for pattern, sub in node.get('patternProperties', {}).items()
                                if re.search(pattern, key))
            result[key] = order_instance(value[key], children, root)
        return result
    if isinstance(value, list):
        return [order_instance(item, [node['items'] for node in expanded
                                     if isinstance(node.get('items'), dict)], root) for item in value]
    return value


def probe(compiled, schema, value, label):
    errors = list(validator_for(schema)(schema).iter_errors(value))
    text = json.dumps(value, ensure_ascii=True, separators=(',', ':'))
    result = dict(label=label, oracle_valid=not errors,
                  oracle_keywords=sorted({e.validator for e in errors}),
                  text=text, **accepts(compiled, text))
    ordered = json.dumps(order_instance(value, [schema], schema), ensure_ascii=True, separators=(',', ':'))
    if ordered != text:
        result['schema_order'] = dict(text=ordered, **accepts(compiled, ordered))
    admitted = text if result['eos_accepted'] else ordered if result.get('schema_order', {}).get('eos_accepted') else None
    if errors and admitted is not None:
        result['token_mask_replay'] = replay_masks(compiled, admitted)
    return result


def audit_task(task_id, variant, output):
    raw = (SPEC / 'schemas' / (task_id + '.schema.json')).read_bytes()
    original = json.loads(raw)
    schema = original if variant == 'raw' else compiler_schema(original)
    edits = []
    if variant == 'finite-backreference':
        schema, edits = rewrite_backreferences(schema)
    if schema != original:
        (output / (task_id + '__' + variant + '.schema.json')).write_text(
            json.dumps(schema, indent=2) + '\n')
    result = dict(task_id=task_id, variant=variant,
                  source_sha256=hashlib.sha256(raw).hexdigest(), edits=edits,
                  strict_mode=False, any_order=False, format_asserted=False)
    started = time.monotonic()
    try:
        compiled, ebnf = compile_grammar(schema)
        result.update(compiled=True, compile_seconds=time.monotonic() - started)
        (output / (task_id + '__' + variant + '.ebnf')).write_text(ebnf)
        examples = json.loads((SPEC / 'examples' / (task_id + '.examples.json')).read_text())
        probes = []
        for kind in ['valid', 'invalid']:
            for index, example in enumerate(examples[kind]):
                value = example['instance'] if kind == 'invalid' else example
                probes.append(probe(compiled, original, value, f'{kind}-example-{index}'))
        if task_id == 'benchmark-stress-44':
            value = copy.deepcopy(examples['valid'][0])
            value['series'] = [{}]
            probes.append(probe(compiled, original, value, 'conditional-series-empty-object'))
        cells = json.loads((RUN / 'run_manifest.json').read_text())['planned_cells']
        paths = [RUN / 'raw' / cell['attempt_id'] / 'final.json'
                 for cell in cells if cell['task']['task_id'] == task_id]
        for path in paths:
            row = json.loads(path.read_text())
            if row['status'] not in ['valid', 'schema_error']:
                continue
            try:
                value = parse_json(row['output'])
            except ValueError:
                continue
            item = probe(compiled, original, value, row['attempt_id'])
            item.update(model=row['model']['id'], setting=row['setting']['id'])
            probes.append(item)
        result['probes'] = probes
    except Exception as error:
        result.setdefault('compiled', False)
        result['error'] = str(error)
    (output / (task_id + '__' + variant + '.json')).write_text(json.dumps(result, indent=2) + '\n')


def fixtures(output):
    cases = [
        ('integer-type', {'type': 'integer'}, [1, 'wrong']),
        ('enum', {'enum': ['a', 'b']}, ['a', 'c']),
        ('integer-minimum', {'type': 'integer', 'minimum': 10}, [10, 9]),
        ('uniqueItems', {'type': 'array', 'items': {'type': 'integer'}, 'uniqueItems': True}, [[1, 2], [1, 1]]),
        ('oneOf-overlap', {'oneOf': [{'type': 'integer'}, {'type': 'number'}]}, [1.5, 1]),
        ('pattern-and-length', {'type': 'string', 'pattern': '^[a-z]+$', 'minLength': 3}, ['abc', 'a']),
        ('conditional', {'type': 'object', 'properties': {'kind': {'type': 'string'}, 'x': {'type': 'integer'}},
                         'required': ['kind'], 'if': {'properties': {'kind': {'const': 'a'}}},
                         'then': {'required': ['x']}}, [{'kind': 'a', 'x': 1}, {'kind': 'a'}]),
        ('propertyNames', {'type': 'object', 'propertyNames': {'pattern': '^[a-z]+$'}}, [{'abc': 1}, {'BAD': 1}]),
        ('not', {'type': 'integer', 'not': {'const': 1}}, [2, 1]),
        ('number-minimum', {'type': 'number', 'minimum': 10}, [10.5, 1.5]),
        ('multipleOf', {'type': 'integer', 'multipleOf': 3}, [6, 7]),
    ]
    results = []
    for name, schema, values in cases:
        result = dict(name=name, schema=schema)
        try:
            compiled, _ = compile_grammar(schema)
            result.update(compiled=True, probes=[probe(compiled, schema, value, str(i))
                                                for i, value in enumerate(values)])
        except Exception as error:
            result.update(compiled=False, error=str(error))
        results.append(result)
    (output / 'fixtures.json').write_text(json.dumps(results, indent=2) + '\n')


def tokenizer_masks(output):
    import xgrammar as xgr
    from transformers import AutoConfig, AutoTokenizer
    model, revision = 'Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
    config = AutoConfig.from_pretrained(model, revision=revision, local_files_only=True)
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=config.vocab_size,
                                             stop_token_ids=[tokenizer.eos_token_id])
    compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
    results = []
    for fixture in json.loads((output / 'fixtures.json').read_text()):
        for item in fixture.get('probes', []):
            if item['oracle_valid'] or not item['eos_accepted']:
                continue
            compiled = compiler.compile_json_schema(fixture['schema'], strict_mode=False, any_order=False)
            ids = tokenizer.encode(item['text'], add_special_tokens=False) + [tokenizer.eos_token_id]
            results.append(dict(name=fixture['name'], text=item['text'], token_ids=ids,
                                oracle_valid=False, **replay_masks(
                                    compiled, item['text'], tokens=ids, vocab_size=config.vocab_size)))
    (output / 'tokenizer_mask_checks.json').write_text(json.dumps(dict(
        model=model, revision=revision, vocab_size=config.vocab_size, gpu_used=False,
        results=results), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker')
    parser.add_argument('--variant', default='raw')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        if args.worker == 'fixtures':
            fixtures(args.output)
        elif args.worker == 'tokenizer':
            tokenizer_masks(args.output)
        else:
            audit_task(args.worker, args.variant, args.output)
        return
    tasks = json.loads((SPEC / 'tasks.json').read_text())
    summary = dict(xgrammar_version=importlib.metadata.version('xgrammar'),
                   jsonschema_version=importlib.metadata.version('jsonschema'),
                   audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   python=sys.version, gpu_used=False, tokenizer='256 UTF-8 bytes + EOS',
                   spec=str(SPEC), source_run=str(RUN), results=[])
    jobs = [('fixtures', 'raw'), ('tokenizer', 'raw')]
    for task in tasks:
        jobs.append((task['task_id'], 'raw'))
        schema = json.loads(Path(task['schema_path']).read_text())
        if schema != compiler_schema(schema):
            jobs.append((task['task_id'], 'format-annotations-removed'))
        if rewrite_backreferences(schema)[1]:
            jobs.append((task['task_id'], 'finite-backreference'))
    for task_id, variant in jobs:
        stem = task_id if task_id in ['fixtures', 'tokenizer'] else task_id + '__' + variant
        command = [sys.executable, '-m', 'benchmarking.grammar_headroom.audit_xgrammar_schema_stress',
                   '--output', str(args.output), '--worker', task_id, '--variant', variant]
        with (args.output / (stem + '.log')).open('w') as log:
            try:
                process = subprocess.run(command, stdout=log, stderr=log, timeout=60)
                status = dict(task_id=task_id, variant=variant, returncode=process.returncode)
            except subprocess.TimeoutExpired:
                status = dict(task_id=task_id, variant=variant, timeout=True)
        summary['results'].append(status)
        (args.output / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
