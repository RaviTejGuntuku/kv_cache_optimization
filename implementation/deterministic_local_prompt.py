"""Deterministic, local question rendering; no model calls or answer rewriting."""
import json
from decimal import Decimal

from implementation.semantic_question_prompt import Kind, _annotation_text, _condition, _json, _option_text


def _clauses(schema):
    if not isinstance(schema, dict):
        return [schema]
    result = []
    rest = dict(schema)
    result.extend(c for child in rest.pop('allOf', []) for c in _clauses(child))
    description = rest.get('description', '')
    for prefix in ('Numeric constraints: ', 'Canonical item constraints: '):
        if isinstance(description, str) and description.startswith(prefix):
            try:
                embedded = json.loads(description[len(prefix):], parse_float=Decimal)
            except ValueError:
                break
            result.extend(_clauses(embedded))
            rest.pop('description')
            break
    if rest:
        result.append(rest)
    return result


def _schemas(packet):
    restrictions = packet.field.restrictions or {}
    clauses = [c for key in ('schema', 'source_schema') if key in restrictions
               for c in _clauses(restrictions[key])]
    seen = set()
    result = []
    for clause in clauses:
        wire = _json(clause)
        if wire not in seen:
            seen.add(wire)
            result.append(clause)
    return result


def _constraints(clauses):
    """Conjunction, with duplicate atoms removed (never last-writer-wins)."""
    parts = []
    bounds = {}
    for clause in clauses:
        if clause is True:
            continue
        if not isinstance(clause, dict):
            parts.append(_condition(clause))
            continue
        for key, value in clause.items():
            if key in {'minimum', 'exclusiveMinimum', 'minLength', 'minItems', 'minProperties', 'minContains'}:
                bounds[key] = max(bounds.get(key, value), value)
            elif key in {'maximum', 'exclusiveMaximum', 'maxLength', 'maxItems', 'maxProperties', 'maxContains'}:
                bounds[key] = min(bounds.get(key, value), value)
            elif key in {'title', 'description'}:
                parts.append(_annotation_text(str(value)))
            else:
                parts.append(_condition({key: value}))
    parts.extend(_condition({key: value}) for key, value in bounds.items())
    return '; '.join(dict.fromkeys(p for p in parts if p and p != 'any value'))


def _record_constraints(clauses, *, canonical_order=False):
    fields = {}
    required = set()
    remaining = []
    for clause in clauses:
        if not isinstance(clause, dict):
            remaining.append(clause)
            continue
        rest = dict(clause)
        required.update(rest.pop('required', []))
        for name, child in rest.pop('properties', {}).items():
            fields.setdefault(name, []).extend(_clauses(child))
        remaining.append(rest)
    lines = []
    for name in sorted(fields) if canonical_order else fields:
        constraints = fields[name]
        lines.append(f'- {_json(name)} ({"required" if name in required else "optional"}): '
                     + _constraints(constraints))
    # Required but undeclared names must remain visible too.
    for name in sorted(required - fields.keys()):
        lines.append(f'- {_json(name)} (required)')
    other = _constraints(remaining)
    if other:
        lines.append('Object constraints: ' + other)
    return '\n'.join(lines)


def _controller(options):
    """Only direct required constants in conjuncts, never conditional/union arms.

    Every option must force a different value of the same field. Otherwise retain
    the full predicates rather than guessing a semantic label.
    """
    forced = []
    for option in options:
        if not isinstance(option.value, dict) or 'schema_json' not in option.value:
            return None
        try:
            schema = json.loads(option.value['schema_json'], parse_float=Decimal)
        except (ValueError, TypeError):
            return None
        clauses = _clauses(schema)
        required = {name for c in clauses if isinstance(c, dict) for name in c.get('required', [])}
        values = {}
        for c in clauses:
            if not isinstance(c, dict):
                continue
            for name, child in c.get('properties', {}).items():
                if name in required and isinstance(child, dict) and 'const' in child:
                    if name in values and _json(values[name]) != _json(child['const']):
                        return None
                    values[name] = child['const']
        forced.append(values)
    common = set.intersection(*(set(v) for v in forced)) if forced else set()
    for name in sorted(common):
        values = [v[name] for v in forced]
        if len({_json(v) for v in values}) == len(options):
            return name, values
    return None


def render_local_question(packet, *, variant='deterministic-local-v1'):
    from implementation.prompt_template_bundle import LOCAL_RENDERERS
    if variant not in LOCAL_RENDERERS:
        raise ValueError('UNKNOWN_LOCAL_RENDERER')
    scalar_fix = variant in {'deterministic-local-v2-scalar', 'deterministic-local-v2-combined', 'deterministic-local-v3', 'deterministic-local-v4'}
    presence_fix = variant in {'deterministic-local-v2-presence', 'deterministic-local-v2-combined', 'deterministic-local-v3', 'deterministic-local-v4'}
    order_fix = variant in {'deterministic-local-v2-order', 'deterministic-local-v2-combined', 'deterministic-local-v3', 'deterministic-local-v4'}
    refined = variant in {'deterministic-local-v3', 'deterministic-local-v4'}
    path = packet.field.path or '/'
    clauses = _schemas(packet)
    types = {t for c in clauses if isinstance(c, dict) for t in
             (c.get('type') if isinstance(c.get('type'), list) else [c.get('type')]) if t}
    restrictions = packet.field.restrictions or {}
    lines = []
    options = packet.options
    controller = _controller(options) if packet.kind == Kind.CATEGORY else None
    if controller:
        name, values = controller
        escaped = name.replace('~', '~0').replace('/', '~1')
        target = packet.field.path.rstrip('/') + '/' + escaped
        lines.append(f'Select {target} from the source.')
    elif packet.native_kind == 'COUNT':
        lines.append(f'How many records belong in {path} according to the source?')
        props = []
        for c in clauses:
            if isinstance(c, dict) and isinstance(c.get('items'), dict):
                props.extend(c['items'].get('properties', {}))
        if props:
            lines.append('Record fields: ' + ', '.join(dict.fromkeys(props)) + '.')
    elif packet.native_kind == 'PRESENCE':
        lines.append(f'Does the source supply {path}?')
        if presence_fix:
            fields = list(dict.fromkeys(name for c in clauses if isinstance(c, dict)
                                       for name in c.get('properties', {})))
            if fields:
                lines.append('Fields: ' + ', '.join(fields) + '.')
    elif packet.kind == Kind.CATEGORY:
        continuation = {o.value for o in options if isinstance(o.value, str)}
        lines.append(f'Are there additional requested fields for {path}?' if
                     continuation == {'finish object', 'add field'} else f'Select {path} from the source.')
    elif packet.kind == Kind.SCALAR_MAP:
        lines.append(f'Extract {path} as a JSON object of supplied keys and values.')
    elif packet.kind == Kind.GROUP:
        lines.append('Extract the following fields from the source, in the listed order.')
    elif packet.kind == Kind.SIMPLE_LIST or types == {'array'}:
        lines.append(f'Extract all {path} supplied by the source.')
    elif types == {'object'}:
        lines.append(f'Extract record {path} from the source.')
    else:
        lines.append(f'Extract {path} from the source.')

    # These are legacy renderer instructions, not author descriptions.
    description = packet.field.description
    for prefix in (
        'Decide whether to include this complex field using the source and requested inclusion policy. Its contents will be requested separately.',
        'Return the number of requested source-supported items in this complex collection; do not count unrelated entities mentioned in the source.',
        'Choose whether the request requires another field in this object.',
    ):
        if description.startswith(prefix):
            description = description[len(prefix):].strip()
    if description:
        lines.append('Meaning: ' + _annotation_text(description))

    if packet.kind != Kind.CATEGORY:
        # COUNT's source_schema describes items, not the integer answer.
        answer_clauses = _clauses(restrictions.get('schema', {})) if packet.native_kind == 'COUNT' else clauses
        constraints = (_record_constraints(answer_clauses, canonical_order=order_fix) if types == {'object'}
                       else _constraints(answer_clauses))
        if constraints:
            lines.append('Effective answer constraints (schema and execution): ' + constraints)
    for i, option in enumerate(options):
        label = _json(controller[1][i]) if controller else _option_text(option.value)
        lines.append((f'{option.index}: {label}' if packet.choice_encoding == 'index' else label) + (' — ' + option.description if option.description else ''))
    for rule in restrictions.get('domain_restrictions', []):
        if not isinstance(rule, dict):
            continue
        if rule.get('instruction') and rule['instruction'] != 'Choose whether the request requires another field in this object.':
            lines.append(_annotation_text(rule['instruction']))
        for key, label in [('blocked_keys', 'Unavailable field names'), ('excluded_keys', 'Already supplied field names'),
                           ('excluded_json_wires', 'Already used values')]:
            if rule.get(key):
                lines.append(label + ': ' + ', '.join(_json(v) for v in rule[key]))

    if refined:
        if packet.native_kind == 'COUNT':
            lines.append('Count the requested records, not repeated mentions of the same record. Do not invent records to fill capacity.')
        elif packet.native_kind == 'PRESENCE':
            lines.append('Include when the source supplies relevant facts for these fields; schema-optional does not mean ignore supplied facts.')
        elif packet.kind == Kind.CATEGORY:
            lines.append('Choose the value supported by the source for this field.')
        elif types == {'string'} and variant == 'deterministic-local-v3':
            minimum = max((c.get('minLength', 0) for c in clauses if isinstance(c, dict)), default=0)
            if minimum:
                lines.append(f'Use source-supported wording of at least {minimum} characters. If an identifier alone is too short, include surrounding source wording. Do not invent details or add filler; preserve identifiers exactly.')
        elif types == {'object'} or packet.kind == Kind.SCALAR_MAP:
            lines.append('Include every requested source-supported field, including optional fields. Keep facts attached to the correct record; do not copy parent metadata into children.')
        if packet.kind == Kind.OPTIONAL_VALUE:
            lines.append('Use the missing marker only when the source supplies no value; zero, false, null, and empty values are not missing.')
    if packet.kind == Kind.CATEGORY:
        lines.append('Return one option index as a JSON integer.' if packet.choice_encoding == 'index'
                     else 'Return one option value as its exact JSON literal.')
    elif packet.kind == Kind.GROUP:
        for field in packet.group_fields:
            field_rules = field.restrictions or {}
            field_clauses = [c for key in ('schema', 'source_schema') if key in field_rules
                            for c in _clauses(field_rules[key])]
            lines.append(f'{field.path} ({"optional" if field.optional else "required"}): '
                         + _constraints(field_clauses)
                         + (' — ' + _annotation_text(field.description) if field.description else ''))
        lines.append('Return a JSON array in this order. Each entry is {"path":PATH,"status":"present","value":VALUE}. Only optional fields may use {"path":PATH,"status":"missing"}.')
    else:
        noun = 'integer' if packet.native_kind == 'COUNT' else next(iter(types)) if len(types) == 1 else 'value'
        answer = f'Return a JSON {noun}.'
        if scalar_fix and types and types <= {'string', 'integer', 'number', 'boolean', 'null'}:
            answer = f'Return only the JSON {noun} value, not the field name or a key-value object.'
        if packet.kind == Kind.OPTIONAL_VALUE:
            answer += ' If not supplied, return {"missing":true}.'
        if types == {'array'} or packet.kind == Kind.SIMPLE_LIST:
            answer += ' Include all requested source-supported items; do not add filler. Preserve source order unless another order is requested.'
        lines.append(answer)
    return '\n'.join(lines)
