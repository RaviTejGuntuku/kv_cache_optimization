"""Exact string labels for finite semantic choices, prepared before decoding."""
from dataclasses import replace
from implementation.run_semantic_tasks import exact_json, parse_json
from implementation.semantic_question_prompt import Option


def literal_inventory(artifact):
    values = set()
    def visit(node):
        if isinstance(node, dict):
            if node.get('op') == 'finite':
                values.update(v for v in node.get('values', []) if isinstance(v, str))
            if node.get('op') == 'literal_choices':
                for wire in node.get('wires', []):
                    value = parse_json(wire)
                    if isinstance(value, str):
                        values.add(value)
            if isinstance(node.get('value_wire'), str):
                value = parse_json(node['value_wire'])
                if isinstance(value, str):
                    values.add(value)
            # Union labels can be schemas with required constant controllers.
            if isinstance(node.get('schema_json'), str):
                visit(parse_json(node['schema_json']))
            if isinstance(node.get('const'), str):
                values.add(node['const'])
            for key, child in node.items():
                if key not in ('transitions', 'token_transitions', 'accepting'):
                    visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)
    visit(artifact)
    return sorted(exact_json(value) for value in values)


def literal_question(lowered, inventory):
    """Only injective string labels; never collapse or invent a branch."""
    from implementation.deterministic_local_prompt import _controller
    q = lowered.question
    if q.native_kind != 'CHOICE' or not q.options:
        return lowered
    controller = _controller(q.options)
    labels = controller[1] if controller else [o.value for o in q.options]
    if not all(isinstance(v, str) for v in labels) or len(set(labels)) != len(labels):
        return lowered
    # Structural navigation remains index-based.
    if not controller and set(labels) <= {'finish object', 'add field'}:
        return lowered
    if not all(exact_json(v) in inventory for v in labels):
        return lowered
    field = q.field
    if controller:
        field = replace(field, path=field.path.rstrip('/')+'/'+controller[0].replace('~','~0').replace('/','~1'))
    options = tuple(Option(o.id, o.index, label, o.description) for o,label in zip(q.options,labels))
    return replace(lowered, question=replace(q, field=field, options=options, choice_encoding='literal'),
                   metadata={**lowered.metadata, 'choice_encoding':'literal'})


def literal_spec(wires):
    """Byte trie with precomputed token transitions and runtime word exclusions."""
    transitions, accepting = [[-1]*256], [False]
    for wire in wires:
        state = 0
        for byte in wire.encode('utf-8'):
            target = transitions[state][byte]
            if target < 0:
                target = len(transitions)
                transitions[state][byte] = target
                transitions.append([-1]*256)
                accepting.append(False)
            state = target
        accepting[state] = True
    return dict(kind='dfa', byte_dfa=dict(transitions=transitions,accepting=accepting),
                max_value_bytes=max(len(w.encode('utf-8')) for w in wires),prepare_exclusions=True)
