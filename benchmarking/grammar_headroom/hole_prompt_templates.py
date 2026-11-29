"""Deterministic experimental prompt renderers; not a compiler or model runner.

Input is a compiler/runtime-bound packet. Do not infer dependencies, constraints,
semantic labels, or feasible options here. Backend settings control reasoning.
"""
import json

VERSION = 'breakpoint-prompts-v1'
STEMS = {
    'CHOICE': 'Select one listed option for {target} that satisfies the task.',
    'PRESENCE': 'Decide whether to include {target} to satisfy the task.',
    'VALUE': 'Provide a value for {target} that satisfies the task.',
    'LIST': 'Provide the complete list for {target} that satisfies the task.',
    'COUNT': 'Choose the number of items for {target} needed to satisfy the task.',
    'GROUP': 'Provide values for {targets} in the listed order to satisfy the task.',
    'CHECK_EVIDENCE': 'Check whether the listed fixed values are compatible with the task and source.',
}
COMPLETIONS = {
    'CHOICE': 'Complete the hole at {target} with one listed option index.',
    'PRESENCE': 'Complete the hole at {target} with one listed presence-option index.',
    'VALUE': 'Complete the value hole at {target}.',
    'LIST': 'Complete the list hole at {target}.',
    'COUNT': 'Complete the count hole at {target}.',
    'GROUP': 'Complete the grouped holes for {targets} in the listed order.',
    'CHECK_EVIDENCE': 'Complete the compatibility check for the listed fixed values.',
}
CODECS = {
    'index': 'One JSON integer option index; not the mapped value.',
    'presence_index': 'One JSON integer presence-option index; not a boolean or null.',
    'json_value': 'Exactly one JSON value of the specified type.',
    'json_list': 'Exactly one JSON list of values.',
    'index_list': 'Exactly one JSON list of option indices; not mapped values.',
    'count': 'One JSON integer item count; not an option index.',
    'tuple': 'One JSON array matching the declared slot order and codecs.',
    'confirmation': 'JSON integer 0 for compatible, or a failure frame.',
}
FAILURES = ('EVIDENCE_MISSING', 'EVIDENCE_AMBIGUOUS', 'SOURCE_SCHEMA_CONFLICT',
            'ANSWER_OUTSIDE_LIMITS', 'MODEL_REFUSED')


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def render(packet, interface='question_answer', encoder=encoded):
    encoded = encoder
    """Pure renderer. Lists preserve caller order; object fields are canonicalized."""
    kind = packet['breakpoint']
    if kind not in STEMS:
        raise ValueError('not a model breakpoint: '+kind)
    if interface not in {'question_answer', 'prefix_hole', 'direct_selection'}:
        raise ValueError('unknown interface: '+interface)
    values = dict(target=encoded(packet['target']), targets=encoded(packet.get('targets', [])))
    lines = [
        'Template: '+VERSION+' / '+interface,
        'Decision: '+encoded(packet['decision_id']),
        'Target: '+values['target'],
        'Task: '+encoded(packet['task']),
        'Source: '+encoded(packet['source']),
        'Already decided: '+encoded(packet['committed']),
        'Description: '+encoded(packet.get('description')),
        'Evidence policy: '+encoded(packet['evidence_policy']),
    ]
    if interface == 'question_answer':
        lines.append('Question: '+STEMS[kind].format(**values))
    elif interface == 'prefix_hole':
        lines += ['Partial document: '+encoded(packet['partial_document']),
                  'Hole marker: '+encoded(packet['hole_marker']),
                  'Completion instruction: '+COMPLETIONS[kind].format(**values)]
    else:
        lines.append('Operation: '+kind)
    if 'targets' in packet: lines.append('Ordered targets: '+encoded(packet['targets']))
    if 'fixed_values' in packet: lines.append('Fixed values: '+encoded(packet['fixed_values']))
    if 'options' in packet:
        lines.append('Options:')
        for i, option in enumerate(packet['options']): lines.append(str(i)+': '+encoded(option))
    lines += [
        'Schema constraints: '+encoded(packet['schema_constraints']),
        'Generation limits: '+encoded(packet['generation_limits']),
        'Domain restrictions: '+encoded(packet.get('domain_restrictions', [])),
        'Answer: '+CODECS[packet['response_codec']],
        'Failure slots: '+encoded(packet.get('failure_slots', [])),
        'Failure codes: '+', '.join(FAILURES)+'.',
        'Failure frame: a raw line feed followed by !FAIL CODE, optionally a space and an allowed failure-slot index. Discard any draft answer before this frame.',
        'Finish with the backend end-of-answer event; do not print EOS notation. Return only the final answer or failure frame, without prose or Markdown fences.',
    ]
    return '\n'.join(lines)+'\n'
