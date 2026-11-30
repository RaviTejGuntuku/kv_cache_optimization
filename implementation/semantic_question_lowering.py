"""Pure native decision -> semantic prompt lowering; no source-answer access."""
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from implementation.run_semantic_tasks import exact_json, parse_json, prompt_packet
from implementation.semantic_question_prompt import Field, Kind, Option, Question


def _canonical(value):
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    return value


def _deref(schema, root):
    seen = set()
    while isinstance(schema, dict) and isinstance(schema.get('$ref'), str) and schema['$ref'].startswith('#/'):
        ref = schema['$ref']
        if ref in seen:
            break
        seen.add(ref)
        target = root
        try:
            for part in ref[2:].split('/'):
                target = target[part.replace('~1', '/').replace('~0', '~')]
        except (KeyError, TypeError):
            break
        schema = target
    return schema


def semantic_path(schema, path):
    """Normalize item positions only where schema identifies an array.

    Numeric object property names remain distinct. Unknown schema structure is
    conservative: no numeric segment is normalized without array evidence.
    """
    node = schema
    parts = []
    for encoded in path.split('/')[1:]:
        node = _deref(node, schema)
        key = encoded.replace('~1', '/').replace('~0', '~')
        array = isinstance(node, dict) and (node.get('type') == 'array' or
            (node.get('type') is None and ('items' in node or 'prefixItems' in node)))
        if array and key.isdigit():
            # Tuple positions have separate semantics, unlike repeated items.
            prefix = node.get('prefixItems', [])
            index = int(key)
            parts.append(encoded if index < len(prefix) else '*')
            node = prefix[index] if index < len(prefix) else node.get('items', True)
        else:
            parts.append(encoded)
            node = node.get('properties', {}).get(key, node.get('additionalProperties', True)) if isinstance(node, dict) else True
    return '/' + '/'.join(parts) if parts else ''


class OptionRegistry:
    """One registry per document; first-seen semantic values never renumber."""
    def __init__(self):
        self._fields = {}

    def options(self, key, values):
        known = self._fields.setdefault(key, {})
        options = []
        mapping = {}
        for runtime_index, value in enumerate(values):
            canonical = exact_json(_canonical(value))
            if canonical not in known:
                index = len(known)
                known[canonical] = Option(id=f'{key}:option:{index}', index=index, value=value)
            option = known[canonical]
            if option.index in mapping:
                raise ValueError('DUPLICATE_NATIVE_OPTION')
            options.append(option)
            mapping[option.index] = runtime_index
        return tuple(options), mapping


@dataclass(frozen=True)
class LoweredQuestion:
    question: Question
    mask_decision: dict[str, Any]
    stable_to_runtime: dict[int, int]
    metadata: dict[str, Any]


def lower_decision(case, decision, registry, *, choice_encoding='index'):
    native_kind = decision['kind']
    if native_kind not in {'CHOICE', 'PRESENCE', 'COUNT', 'VALUE', 'OPTIONAL_VALUE', 'LIST_VALUE', 'MAP_VALUE'}:
        raise ValueError('UNSUPPORTED_SEMANTIC_DECISION: ' + str(native_kind))
    surrogate = {**decision, 'kind': 'VALUE' if native_kind in {'OPTIONAL_VALUE', 'LIST_VALUE', 'MAP_VALUE'} else native_kind,
                 'committed': decision.get('committed', {})}
    # Project only a deliberately reference-free case. Legacy prompt_packet
    # constructs document context internally, but none is returned to the hole.
    projected_case = dict(id=case.get('id', 'semantic'), schema=case['schema'], task='', source='',
                          max_output_bytes=case.get('max_output_bytes'))
    if 'numeric_profile' in case:
        projected_case['numeric_profile'] = case['numeric_profile']
    packet = prompt_packet(projected_case, surrogate, 0)
    local = packet['schema_constraints']['local']
    constraints = deepcopy(decision.get('schema_constraints', local))
    description = packet.get('description') or ''
    if not description:
        root = case['schema']
        for pointer, metadata in sorted(surrogate['committed'].items(), key=lambda item:len(item[0])):
            if pointer.endswith('/@schema') and isinstance(metadata, dict) and 'schema_json' in metadata:
                scope = pointer[:-len('/@schema')]
                if decision['path'] == scope or decision['path'].startswith(scope + '/'):
                    root = parse_json(metadata['schema_json'])
        resolved = _deref(local, root)
        if isinstance(resolved, dict):
            description = resolved.get('description', '')
    restrictions = {'schema': constraints}
    if local is not True and exact_json(_canonical(local)) != exact_json(_canonical(constraints)):
        restrictions['source_schema'] = deepcopy(local)
    if packet.get('domain_restrictions'):
        restrictions['domain_restrictions'] = deepcopy(packet['domain_restrictions'])
    options = ()
    mapping = {}
    if native_kind in {'CHOICE', 'PRESENCE'}:
        key = semantic_path(case['schema'], decision['path']) + ':' + decision.get('role', native_kind)
        options, mapping = registry.options(key, [o['value'] for o in packet['options']])
        kind = Kind.CATEGORY
        if native_kind == 'PRESENCE':
            description = ('Decide whether to include this complex field using the source and requested inclusion policy. '
                           'Its contents will be requested separately. ' + description).strip()
    elif native_kind == 'COUNT':
        kind = Kind.VALUE
        description = ('Return the number of requested source-supported items in this complex collection; '
                       'do not count unrelated entities mentioned in the source. ' + description).strip()
        restrictions['schema'] = {'type': 'integer', 'minimum': decision['min_count'], 'maximum': decision['max_count']}
    else:
        kind = {'VALUE':Kind.VALUE, 'OPTIONAL_VALUE':Kind.OPTIONAL_VALUE,
                'LIST_VALUE':Kind.SIMPLE_LIST, 'MAP_VALUE':Kind.SCALAR_MAP}[native_kind]
    field = Field(decision['path'], description=description, restrictions=restrictions,
                  optional=native_kind == 'OPTIONAL_VALUE')
    question = Question(kind, field, options=options, choice_encoding=choice_encoding)
    mask = deepcopy(decision)
    if options:
        mask['semantic_index_values'] = list(mapping)
        mask['options'] = [dict(id=o.id, index=o.index, value=o.value) for o in options]
    return LoweredQuestion(question, mask, mapping,
                           dict(native_kind=native_kind, native_path=decision['path'],
                                projected_description=field.description,
                                native_schema_constraints=deepcopy(decision.get('schema_constraints'))))
