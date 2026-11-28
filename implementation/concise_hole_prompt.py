"""Opt-in semantic hole prompts. Summaries never define the enforced domain."""
import hashlib
import json
from decimal import Decimal

from benchmarking.grammar_headroom.hole_prompt_templates import CODECS, FAILURES, STEMS

VERSION = 'concise-hole-v1'
WITNESS_STEM = ('Produce one JSON instance that validates against the following schema. '
                'Any valid instance is acceptable. Reason about its requirements before answering. '
                'Return only the JSON instance as your final answer.')


def encoded(value):
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError('Non-finite JSON decimal')
        return str(value)
    if isinstance(value, dict):
        return '{' + ','.join(encoded(k) + ':' + encoded(v) for k, v in sorted(value.items())) + '}'
    if isinstance(value, list):
        return '[' + ','.join(map(encoded, value)) + ']'
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def decoded(text):
    return json.loads(text, parse_float=Decimal)


def schema_summary(schema, depth=1):
    """Shallow semantic projection; never treat conditional guards as facts.

    Preserve conjunction clauses separately: merging enums/required/annotations
    naively can misrepresent intersections. The engine enforces omitted details.
    """
    if isinstance(schema, bool):
        return {'allowed': schema}
    if not isinstance(schema, dict):
        raise ValueError('Expected a JSON Schema object or boolean')
    keys = ('title', 'description', 'type', 'const', 'enum', 'required',
            'minLength', 'maxLength', 'pattern', 'minimum', 'maximum',
            'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf',
            'minItems', 'maxItems', 'uniqueItems', 'minContains', 'maxContains',
            'minProperties', 'maxProperties', 'dependentRequired')
    summary = {k: schema[k] for k in keys if k in schema}
    if '$ref' in schema:
        summary['reference'] = schema['$ref']
    if schema.get('additionalProperties') is False:
        summary['other_fields_allowed'] = False
    if 'properties' in schema:
        if depth > 0:
            summary['fields'] = {k: schema_summary(v, depth - 1)
                                 for k, v in schema['properties'].items()}
        else:
            summary['field_names'] = list(schema['properties'])
    if depth > 0 and 'items' in schema and isinstance(schema['items'], (dict, bool)):
        summary['items'] = schema_summary(schema['items'], depth - 1)
    if 'allOf' in schema:
        clauses = [schema_summary(s, depth) for s in schema['allOf']]
        summary['all_required'] = clauses
    for keyword in ('oneOf', 'anyOf'):
        if keyword in schema:
            summary[keyword] = [schema_summary(s, 0) for s in schema[keyword]]
    if 'if' in schema:
        summary['conditional_rules_enforced_by_engine'] = True
    if 'not' in schema:
        summary['exclusions_enforced_by_engine'] = True
    return summary


def _lookup(value, pointer):
    for component in pointer.split('/')[1:]:
        key = component.replace('~1', '/').replace('~0', '~')
        if isinstance(value, dict):
            value = value[key]
        elif isinstance(value, list):
            value = value[int(key)]
        else:
            raise KeyError(key)
    return value


def committed_values(committed):
    """Remove only engine schema metadata and provably redundant descendants."""
    values = {}
    for pointer, value in committed.items():
        if pointer.endswith('/@schema'):
            continue
        if isinstance(value, dict) and set(value) == {'serialized_json'}:
            value = decoded(value['serialized_json'])
        values[pointer] = value
    retained = {}
    for pointer in sorted(values, key=lambda p: (len(p.split('/')), p)):
        redundant = False
        for ancestor in (pointer[:i] for i, char in enumerate(pointer) if char == '/'):
            if ancestor in retained:
                value = retained[ancestor]
                try:
                    relative = pointer[len(ancestor):]
                    if relative.endswith('/@count'):
                        collection = _lookup(value, relative[:-len('/@count')])
                        if not isinstance(collection, list):
                            raise KeyError(relative)
                        nested = len(collection)
                    else:
                        nested = _lookup(value, relative)
                    redundant = encoded(nested) == encoded(values[pointer])
                except (KeyError, IndexError, ValueError):
                    pass
                if redundant:
                    break
        if not redundant:
            retained[pointer] = values[pointer]
    return retained


def option_summary(option, role=None, depth=1):
    value = option['value']
    # A literal object is data even if its keys resemble engine metadata.
    if role != 'literal_choice' and isinstance(value, dict) and set(value) == {'schema_json'}:
        return {'schema_choice': schema_summary(decoded(value['schema_json']), depth)}
    return {'value': value}


def restriction_summary(restriction, allow_failure_frames=True):
    result = dict(restriction)
    if not allow_failure_frames and 'instruction' in result:
        result['instruction'] = result['instruction'].replace(
            ' If the source requires a duplicate, report !FAIL SOURCE_SCHEMA_CONFLICT.', '')
    for key in ('matching_schema', 'selected_contains_constraint'):
        if key in result:
            result[key] = schema_summary(result[key])
    return result


class PromptContextLimit(ValueError):
    def __init__(self, stats):
        super().__init__('Evidence-preserving prompt exceeds available context; no content was truncated')
        self.stats = stats


def render_with_stats(packet, reasoning=None, *, reasoning_policy='omit',
                      task_schema_policy='preserve', allow_failure_frames=True, contract=None, token_counter=None,
                      max_prompt_tokens=None):
    if reasoning_policy not in ('omit', 'full'):
        raise ValueError('Unknown reasoning policy')
    if task_schema_policy not in ('preserve', 'project_exact_witness'):
        raise ValueError('Unknown task schema policy')
    if max_prompt_tokens is not None and token_counter is None:
        raise ValueError('Context checking requires the backend token counter')
    kind = packet['breakpoint']
    if kind not in STEMS:
        raise ValueError('Unknown model breakpoint')
    question = STEMS[kind]
    summary_depth = 1
    if contract is not None:
        if contract.get('version') != 'compiler-hole-contract-v1' or contract.get('renderer') != VERSION:
            raise ValueError('Unsupported compiler prompt contract')
        policy = contract.get('context_policy', {})
        required_policy = {'schema_options': 'semantic-summary',
                           'committed_values': 'deduplicate-exact-ancestors',
                           'task_and_source': 'preserve-evidence',
                           'reasoning': 'explicit-caller-policy',
                           'failure_frames': 'backend-capability'}
        if any(policy.get(key) != value for key, value in required_policy.items()):
            raise ValueError('Unsupported compiler prompt context policy')
        summary_depth = policy.get('schema_summary_depth')
        if type(summary_depth) is not int or summary_depth < 0:
            raise ValueError('Invalid compiler schema summary depth')
        template = contract.get('templates', {}).get(kind, {})
        if template.get('response_codec') != packet['response_codec']:
            raise ValueError('Compiler prompt codec does not match runtime decision')
        question = template.get('question')
        if not isinstance(question, str):
            raise ValueError('Missing compiler question stem')
    task = packet['task']
    projected = False
    prefix = next((p for p in (WITNESS_STEM + '\nSchema: ', WITNESS_STEM + '\nSchema:\n')
                   if isinstance(task, str) and task.startswith(p)), None)
    if task_schema_policy == 'project_exact_witness' and prefix is not None:
        try:
            embedded = decoded(task[len(prefix):])
            if encoded(embedded) == encoded(packet['schema_constraints']['document']):
                task = WITNESS_STEM + ' The engine retains and enforces the supplied schema.'
                projected = True
        except (ValueError, KeyError):
            pass
    sections = []
    def add(label, value):
        sections.append((label, label + ': ' + (value if isinstance(value, str) else encoded(value))))
    add('Template', VERSION)
    add('Decision', packet['target'])
    add('Task', task)
    add('Source', packet.get('source', ''))
    add('Already decided', committed_values(packet.get('committed', {})))
    if packet.get('description'):
        add('Description', packet['description'])
    add('Evidence policy', packet.get('evidence_policy', 'Use task and source; do not invent unsupported facts.')
        if allow_failure_frames else 'Use supplied evidence and explicit task rules. Do not invent missing facts.')
    if reasoning_policy == 'full' and reasoning:
        add('Prior reasoning', reasoning['text'] if isinstance(reasoning, dict) else reasoning)
    add('Question', question.format(target=packet['target'], targets=encoded(packet.get('targets', []))))
    if 'targets' in packet:
        add('Ordered targets', packet['targets'])
    if 'fixed_values' in packet:
        add('Fixed values', packet['fixed_values'])
    if 'options' in packet:
        for index, option in enumerate(packet['options']):
            add(str(index), option_summary(option, packet.get('hole_role'), summary_depth))
    add('Local constraint summary', schema_summary(packet['schema_constraints']['local'], summary_depth))
    add('Generation limits', packet.get('generation_limits', {}))
    if packet.get('domain_restrictions'):
        add('Restrictions', [restriction_summary(r, allow_failure_frames) for r in packet['domain_restrictions']])
    add('Enforcement', 'The engine enforces the complete schema; summaries omit nested implementation detail.')
    answer_format = CODECS[packet['response_codec']]
    if not allow_failure_frames and packet['response_codec'] == 'confirmation':
        answer_format = 'JSON integer 0 for compatible.'
    add('Answer', answer_format)
    if allow_failure_frames:
        if packet.get('failure_slots'):
            add('Failure slots', packet['failure_slots'])
        add('Failure', 'If evidence cannot support an answer, return a newline followed by !FAIL CODE. Codes: ' + ', '.join(FAILURES))
        add('Output', 'Return only the answer or failure frame; finish with the backend end-of-answer event.')
    else:
        add('Output', 'Return only the answer; finish with the backend end-of-answer event.')
    text = '\n'.join(value for _, value in sections) + '\n'
    stats = dict(version=VERSION, reasoning_policy=reasoning_policy,
                 allow_failure_frames=allow_failure_frames,
                 compiler_contract_version=contract.get('version') if contract is not None else None,
                 compiler_contract_sha256=hashlib.sha256(encoded(contract).encode()).hexdigest() if contract is not None else None,
                 task_schema_policy=task_schema_policy, task_schema_projected=projected,
                 option_count=len(packet.get('options', [])),
                 option_value_sha256=[hashlib.sha256(encoded(o['value']).encode()).hexdigest()
                                      for o in packet.get('options', [])],
                 committed_input_entries=len(packet.get('committed', {})),
                 committed_rendered_entries=len(committed_values(packet.get('committed', {}))),
                 source_sha256=hashlib.sha256(encoded(packet.get('source', '')).encode()).hexdigest(),
                 original_task_sha256=hashlib.sha256(encoded(packet['task']).encode()).hexdigest(),
                 prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                 prompt_characters=len(text), prompt_bytes=len(text.encode()),
                 section_characters={label: len(value) for label, value in sections},
                 truncated=False)
    if token_counter is not None:
        stats['prompt_tokens'] = token_counter(text)
        stats['max_prompt_tokens'] = max_prompt_tokens
        if max_prompt_tokens is not None and stats['prompt_tokens'] > max_prompt_tokens:
            raise PromptContextLimit(stats)
    return text, stats


def render(packet, reasoning=None, **kwargs):
    return render_with_stats(packet, reasoning, **kwargs)[0]
