"""Frozen inputs, semantics-preserving rewrites, grid and independent scoring."""
import copy
import hashlib
import itertools
import json
from pathlib import Path
import re

from jsonschema.validators import validator_for

SPEC = Path('experiments/specs/structured_generation_headroom')
SOURCE = Path('experiments/specs/20261108__schema_stress_24')
SYSTEMS = ('unconstrained', 'xgrammar', 'llguidance', 'lmql')
NORMALIZATION_VERSION = 'schema-preserving-v1'
MANIFEST_SHA256 = '08dbcbd779397afd179ef4e4d43484c9b9773c080b35e3d305cab62388262f24'
PILOT_TASKS = {10, 35, 38, 40, 44}
MODEL_REGISTRY = (
    ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'),
    ('Qwen/Qwen3-14B', '40c069824f4251a91eefaf281ebe4c544efd3e18'),
    ('mistralai/Mistral-7B-Instruct-v0.3', 'c170c708c41dac9275d15a8fff4eca08d52bab71'),
    ('mistralai/Mistral-Small-24B-Instruct-2501', '9527884be6e5616bdd54de542f9ae13384489724'),
)
# Active scope reduced by the user to one open model; keep other pins for provenance.
MODELS = MODEL_REGISTRY[:1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(',', ':')).encode()).hexdigest()


def resolve(root, ref):
    if not ref.startswith('#/'):
        raise ValueError('Only local JSON Pointer references can be inlined')
    node = root
    path = []
    for part in ref[2:].split('/'):
        key = part.replace('~1', '/').replace('~0', '~')
        path.append(int(key) if isinstance(node, list) else key)
        node = node[path[-1]]
    return node, path


def schema_nodes(root):
    """Visit assertion positions, including targets in custom definition namespaces."""
    pending = [(root, [])]
    seen = set()
    maps = ('properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas')
    singles = ('items', 'additionalItems', 'additionalProperties', 'unevaluatedProperties',
               'unevaluatedItems', 'propertyNames', 'contains', 'not', 'if', 'then', 'else')
    arrays = ('oneOf', 'anyOf', 'allOf', 'prefixItems')
    while pending:
        node, path = pending.pop()
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        yield node, path
        if isinstance(node.get('$ref'), str) and node['$ref'].startswith('#/'):
            target, pointer = resolve(root, node['$ref'])
            pending.append((target, pointer))
        for key in maps:
            for name, child in node.get(key, {}).items():
                pending.append((child, path+[key, name]))
        for key in singles:
            child = node.get(key)
            if isinstance(child, list):
                pending.extend((v, path+[key, i]) for i, v in enumerate(child))
            else:
                pending.append((child, path+[key]))
        for key in arrays:
            pending.extend((v, path+[key, i]) for i, v in enumerate(node.get(key, [])))


def normalize(original):
    schema = copy.deepcopy(original)
    edits = []

    def record(path, rule, before, after):
        edits.append(dict(path=path, rule=rule, before=before, after=after))

    for node, path in list(schema_nodes(schema)):
        if 'format' in node:
            record(path+['format'], 'nonasserting-format', node.pop('format'), None)
        pattern = node.get('pattern')
        if isinstance(pattern, str):
            match = re.fullmatch(r'\^%\(([a-z|]+)\)%\.\+%\\1%\$', pattern)
            if match:
                replacement = '^('+'|'.join('%'+v+'%.+%'+v+'%' for v in match[1].split('|'))+')$'
                node['pattern'] = replacement
                record(path+['pattern'], 'finite-literal-backreference', pattern, replacement)
    # Inline only direct references in oneOf arms. Each source arm is considered
    # once, so recursive schemas cannot cause unbounded expansion.
    for node, path in list(schema_nodes(schema)):
        for i, arm in enumerate(node.get('oneOf', [])):
            if isinstance(arm, dict) and set(arm) == {'$ref'} and arm['$ref'].startswith('#/'):
                target, _ = resolve(schema, arm['$ref'])
                replacement = copy.deepcopy(target)
                node['oneOf'][i] = replacement
                record(path+['oneOf', i], 'inline-local-oneof-reference', arm, replacement)
    for node, path in list(schema_nodes(schema)):
        arms = node.get('oneOf', [])
        props = node.get('properties', {})
        if len(arms) < 2 or node.get('type') != 'object' or node.get('additionalProperties') is not False:
            continue
        if 'patternProperties' in node:
            continue
        keys = []
        for arm in arms:
            if not isinstance(arm, dict) or set(arm)-{'required', 'properties'} or len(arm.get('required', [])) != 1:
                break
            key = arm['required'][0]
            if key not in props or any(k != key or v != props[key] for k, v in arm.get('properties', {}).items()):
                break
            keys.append(key)
        if len(keys) != len(arms) or len(set(keys)) != len(keys):
            continue
        before = copy.deepcopy(node)
        base = {k:copy.deepcopy(v) for k, v in node.items() if k != 'oneOf'}
        alternatives = []
        for key in keys:
            branch = copy.deepcopy(base)
            branch['required'] = list(dict.fromkeys(branch.get('required', [])+[key]))
            for other in keys:
                if other != key:
                    branch['properties'].pop(other)
            alternatives.append(branch)
        node.clear()
        node['anyOf'] = alternatives
        record(path, 'closed-object-presence-xor', before, copy.deepcopy(node))
    return schema, edits


def tasks():
    raw = (SOURCE/'tasks.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError('Frozen task manifest changed')
    rows = json.loads(raw)
    assert len(rows) == 24
    return rows


def plan(phase='primary', models=None):
    result = []
    for task, (model, revision), seed in itertools.product(tasks(), MODELS if models is None else models, [0]):
        if phase == 'pilot' and int(task['task_id'].split('-')[-1]) not in PILOT_TASKS:
            continue
        # Counterbalance without relying on Python's randomized hash().
        offset = int(digest([task['task_id'], model, seed])[:8], 16) % len(SYSTEMS)
        for order in range(len(SYSTEMS)):
            system = SYSTEMS[(order+offset) % len(SYSTEMS)]
            identity = dict(task_id=task['task_id'], model=model, revision=revision,
                            system=system, seed=seed, phase=phase)
            result.append(dict(**identity, order=order, attempt_id=digest(identity)[:24]))
    return result


def rng_seed(model, task, seed, phase):
    return int(digest([model, task, seed, phase])[:16], 16) % (2**63-1)


def parse_document(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate_key: '+key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError('non_json_constant: '+value)

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def score(text, schema):
    try:
        instance = parse_document(text)
    except (ValueError, TypeError) as error:
        message = str(error)
        subtype = ('duplicate_key' if message.startswith('duplicate_key:') else
                   'non_json_constant' if message.startswith('non_json_constant:') else
                   'markdown_or_prose' if isinstance(text, str) and text.lstrip().startswith('```') else
                   'escape' if 'Invalid \\escape' in message or 'Invalid \\u' in message or 'Invalid control character' in message else
                   'json_syntax')
        return dict(status='json_error', json_syntax_ok=False, schema_ok=False,
                    errors=[dict(kind=subtype, message=message)])
    errors = []
    for error in validator_for(schema)(schema).iter_errors(instance):
        errors.append(dict(validator=error.validator, message=error.message,
                           path=list(error.path), schema_path=list(error.schema_path),
                           context=[dict(validator=e.validator, message=e.message,
                                         path=list(e.path), schema_path=list(e.schema_path)) for e in error.context]))
    return dict(status='schema_error' if errors else 'valid', json_syntax_ok=True,
                schema_ok=not errors, errors=errors)
