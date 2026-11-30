"""Experimental pure renderer; no schema, masks, options or task facts are inferred."""
from copy import deepcopy
from implementation.semantic_question_prompt import (
    Kind, _json, _condition, _option_text, _annotation_text, acknowledge_choice,
)

VERSION = 'compact-questions-v1'
CONTRACTS = {
    Kind.CATEGORY: 'Choose the source-supported option. Return its index as a JSON integer.',
    Kind.VALUE: 'Return the source-supported value as JSON, not a field-name object.',
    Kind.OPTIONAL_VALUE: 'Return the source-supported value as JSON, or {"missing":true} if absent or excluded. Null, false, zero and empty values are not missing.',
    Kind.SIMPLE_LIST: 'Return the complete JSON array of source-supported scalar items. No count or filler. Preserve requested order, otherwise source order.',
    Kind.SCALAR_MAP: 'Return the complete JSON object of source-supported entries with scalar values. Use {} if none. Every key, including "missing", is data.',
    Kind.GROUP: 'Return one JSON array in field order: {"path":PATH,"status":"present","value":VALUE} per field. Only optional fields may use {"path":PATH,"status":"missing"}. Null, false and zero are present.',
}


def render_question(question, *, schema_context='omit'):
    if schema_context not in ('include', 'omit'):
        raise ValueError('INVALID_SCHEMA_CONTEXT')
    lines = ['Field: ' + question.field.path]
    def add(text):
        if text and text not in lines:
            lines.append(text)
    add(_annotation_text(question.field.description) if schema_context == 'omit' else question.field.description)
    restrictions = question.field.restrictions or {}
    for key in ('schema', 'source_schema'):
        if key in restrictions:
            add('Constraints: ' + (_condition(restrictions[key]) if schema_context == 'omit' else _json(restrictions[key])))
    unavailable = []
    instructions = []
    for rule in restrictions.get('domain_restrictions', []):
        if not isinstance(rule, dict):
            continue
        if rule.get('instruction'):
            instructions.append(rule['instruction'])
        for key in ('blocked_keys', 'excluded_keys'):
            unavailable.extend(_json(v) for v in rule.get(key, []))
        unavailable.extend(rule.get('excluded_json_wires', []))
    for text in instructions:
        add(_annotation_text(text) if schema_context == 'omit' else text)
    if unavailable:
        add('Unavailable values/keys: ' + ', '.join(dict.fromkeys(unavailable)))
    for option in question.options:
        value = _option_text(option.value) if schema_context == 'omit' else _json(option.value)
        add(str(option.index) + ': ' + value + (' — ' + option.description if option.description else ''))
    for field in question.group_fields:
        add('Field: ' + field.path + (' (optional)' if field.optional else ' (required)') +
            (' — ' + field.description if field.description else ''))
        if field.restrictions:
            add('Constraints for ' + field.path + ': ' + (_condition(field.restrictions) if schema_context == 'omit' else _json(field.restrictions)))
    answer = CONTRACTS[question.kind]
    if question.kind == Kind.CATEGORY and question.choice_encoding == 'literal':
        answer = 'Choose the source-supported option. Return its exact JSON value, not an index.'
    add('Answer: ' + answer)
    return dict(role='user', content='\n'.join(lines))


def render_ack(question, answer, *, schema_context='omit'):
    """Use existing stable option validation; never reinterpret index as a value."""
    return acknowledge_choice(question, answer, schema_context=schema_context)


def build_messages(initial_messages, question, *, mode='independent', history=(),
                   accepted_state=(), schema_context='omit'):
    """Caller owns dependency selection. No committed-state discovery or truncation.

    Sequential history contains only turns after initial_messages. Independent
    mode refuses history; explicit accepted_state is an ordered (path,value) list.
    """
    if mode not in ('independent', 'sequential'):
        raise ValueError('UNKNOWN_CONTEXT_MODE')
    if mode == 'independent' and history:
        raise ValueError('INDEPENDENT_CONTEXT_FORBIDS_HISTORY')
    messages = deepcopy(list(initial_messages)) + deepcopy(list(history))
    current = render_question(question, schema_context=schema_context)
    state = list(accepted_state)
    if len({path for path, _ in state}) != len(state):
        raise ValueError('DUPLICATE_ACCEPTED_STATE_PATH')
    if state:
        current['content'] = 'Accepted dependencies:\n' + '\n'.join(path + ': ' + _json(value) for path, value in state) + '\n' + current['content']
    if messages and messages[-1]['role'] == 'user':
        messages[-1]['content'] += '\n\n' + current['content']
    else:
        messages.append(current)
    return messages


def rendered_content_bytes(messages):
    """Exact content-byte envelope, NOT a token or chat-wrapper bound.

    Includes all dynamic paths/options/state supplied to build_messages. Admission
    must tokenize the final chat template; no unsupported future-state bound is claimed.
    """
    return sum(len(m['content'].encode('utf-8')) for m in messages)
