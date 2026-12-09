"""Request-owned context certificates for the short, deterministic prompt backend.

This is an upper bound for *all* bounded executions, not a search for one witness.
The reusable artifact remains independent of the task text and context window.
"""
from copy import deepcopy
from functools import lru_cache
import hashlib
import math

from implementation.context_plan import lower_context_plan, fold_cost
from implementation.run_semantic_tasks import exact_json, parse_json
from implementation.semantic_question_prompt import build_context
from implementation.semantic_question_lowering import _leading_description, _source_field, _deref
from implementation.prompt_model_catalog import adapt_context

VERSION = 'static-short-questions-v1'
STEMS = {
    'CHOICE': 'Choose the source-supported option. Answer with its integer index.',
    'PRESENCE': 'Should this field be included? Answer with the option index.',
    'COUNT': 'How many source-supported items belong in this collection? Answer with an integer.',
    'VALUE': 'Extract this value from the source. Answer with the JSON value only.',
    'OPTIONAL_VALUE': 'Extract this value, or answer {"missing":true} if absent or excluded. Null, false and zero are values.',
    'LIST_VALUE': 'Extract the complete relevant list. Answer with a JSON array; do not invent filler items.',
    'MAP_VALUE': 'Extract the complete relevant mapping. Answer with a JSON object; use {} if none. Do not invent keys.',
}
ROLES = {
    'additional_field_presence': 'Does the source require another field? Do not invent fields.',
    'additional_field_key': 'Give the name of the next source-supported field as a JSON string.',
    'additional_key_domain': 'Choose the kind of source-supported field to add.',
    'contains_count': 'Choose how many items satisfy the matching requirement.',
    'contains_partition': 'Choose the matching category of the next item.',
    'conditional_choice': 'Choose the controller value supported by the source.',
}
ASSERTIONS = ('type', 'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum',
              'multipleOf', 'minLength', 'maxLength', 'pattern', 'format',
              'minItems', 'maxItems', 'uniqueItems', 'minContains', 'maxContains', 'enum', 'const')


def digest(value):
    return hashlib.sha256(exact_json(value).encode()).hexdigest()


class ContextAdmissionError(ValueError):
    status = 'execution_configuration_rejected'

    def __init__(self, certificate):
        self.certificate = certificate
        self.code = 'CONTEXT_COMPLETION_UNCERTIFIED'
        super().__init__(f'{self.code}: need an upper bound of {certificate["required_context_tokens"]} '
                         f'tokens, window is {certificate["context_limit"]}; no model call started')


class ByteChatTokenizer:
    """Reference byte tokenizer for CPU execution/adversary tests, not an LLM."""
    all_special_ids = [256]

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, **kwargs):
        text = ''.join(m['role'] + ':' + m['content'] + '\n' for m in messages) + 'assistant:'
        return self.encode(text) if kwargs.get('tokenize', True) else text


# Audited text-only, reasoning-off chat and encoding profiles. A changed template
# or tokenizer must be audited, rather than silently inheriting this certificate.
PROFILES = {
    # Ministral 2410: no normalizer/prefix insertion, byte-level BPE; audited V3 framing.
    '06051e741f561e4584704180944a0ec4b5108260dd331f20a73abfe54501aa2f':
        ('e4676cb56dffea7782fd3e2b577cfaf1e123537e6ef49b3ec7caa6c095c62272', 'byte_bpe'),
    'a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794':
        ('a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8', 'nfc_byte_bpe'),
    'b416887368c51e5dd129e48ee8016c89b538601b778b1e16fcb22567ef302b34':
        ('e4676cb56dffea7782fd3e2b577cfaf1e123537e6ef49b3ec7caa6c095c62272', 'byte_bpe'),
    '6a29b21cd60345826c6fa6c3346879b89263f09ecece51117f832e1e879c2783':
        ('e16746b40344d6c5b5265988e0328a0bf7277be86f1c335156eae07e29c82826', 'metaspace_bpe'),
}


@lru_cache(maxsize=1)
def nfc_byte_expansion():
    # NFD is an upper bound on NFC UTF-8 length. Canonical reordering preserves
    # that length. Use the installed tokenizer's Unicode tables, not Python's.
    from tokenizers.normalizers import NFD
    normalizer = NFD()
    maximum = 1
    for codepoint in range(0x110000):
        if 0xD800 <= codepoint <= 0xDFFF:
            continue
        char = chr(codepoint)
        maximum = max(maximum, math.ceil(len(normalizer.normalize_str(char).encode()) / len(char.encode())))
    return maximum


class EncodingProfile:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        if type(tokenizer) is ByteChatTokenizer:
            self.identity, self.factor, self.extra = 'reference-utf8-bytes-v1', 1, 0
            self.kind = 'reference'
            return
        backend = getattr(tokenizer, 'backend_tokenizer', None)
        template = getattr(tokenizer, 'chat_template', None)
        if backend is None or not isinstance(template, str):
            raise ValueError('CONTEXT_TOKENIZER_PROFILE_UNSUPPORTED')
        identity = hashlib.sha256(backend.to_str().encode()).hexdigest()
        template_hash = hashlib.sha256(template.encode()).hexdigest()
        if identity not in PROFILES or PROFILES[identity][0] != template_hash:
            raise ValueError('CONTEXT_TOKENIZER_PROFILE_UNSUPPORTED')
        kind = PROFILES[identity][1]
        self.kind = kind
        self.identity = identity + ':' + template_hash
        self.factor = nfc_byte_expansion() if kind == 'nfc_byte_bpe' else 3 if kind == 'metaspace_bpe' else 1
        self.extra = 3 if kind == 'metaspace_bpe' else 0

    def bound_text(self, text):
        # For known NFC input, NFD byte length bounds the normalized byte BPE
        # alphabet without charging every ASCII byte for Unicode expansion.
        # Decomposition is additive across segment boundaries up to reordering;
        # joining an unknown neighboring segment does not invalidate the sum.
        if self.kind == 'nfc_byte_bpe':
            from tokenizers.normalizers import NFD
            return len(NFD().normalize_str(text).encode('utf-8'))
        return self.bound(len(text.encode('utf-8')))

    def bound(self, utf8_bytes):
        # Byte BPE can merge but cannot increase its byte alphabet length.
        # Metaspace replaces a space with up to three bytes, plus one prefix.
        return self.factor * utf8_bytes + self.extra


def _metadata_nodes(value):
    """Visit schema/plan metadata without traversing automaton tables."""
    if isinstance(value, dict):
        yield value
        for key, child in value.items():
            if key in {'transitions', 'accepting', 'completion_costs', 'capacity_by_length', 'cost_by_count'}:
                continue
            if (key.endswith('schema_json') or key == 'constraints_json') and isinstance(child, str):
                yield from _metadata_nodes(parse_json(child))
            else:
                yield from _metadata_nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _metadata_nodes(child)


def _description(schema, decision):
    projected = _source_field(schema, decision)
    if projected is not None:
        return _leading_description(projected[1])
    node = schema
    for segment in decision['path'].split('/')[1:]:
        node = _deref(node, schema)
        if not isinstance(node, dict):
            return ''
        key = segment.replace('~1', '/').replace('~0', '~')
        if key in node.get('properties', {}):
            node = node['properties'][key]
        elif key.isdigit() and (node.get('type') == 'array' or 'items' in node or 'prefixItems' in node):
            prefix = node.get('prefixItems', [])
            node = prefix[int(key)] if int(key) < len(prefix) else node.get('items', True)
        else:
            node = node.get('additionalProperties', True)
    node = _deref(node, schema)
    return _leading_description(node.get('description', '')) if isinstance(node, dict) else ''


def short_question(case, decision, lowered):
    """No conversation replay or schema dumps in questions.

    Rich constraints stay in the initial schema (when enabled) and native masks.
    This backend exposes shallow local assertions and exact semantic choices.
    """
    lines = ['Field: ' + decision['path'], STEMS[decision['kind']]]
    if decision.get('role') in ROLES:
        lines.append(ROLES[decision['role']])
    description = _description(case['schema'], decision)
    if description:
        lines.append(description)
    if decision.get('role') in {'additional_field_presence','additional_field_key','additional_key_domain'}:
        lines.append('Handled/reserved field names: ' + exact_json(decision.get('blocked_keys', [])))
    constraints = decision.get('schema_constraints', {})
    if isinstance(constraints, dict) and isinstance(constraints.get('description'), str):
        for prefix in ('Numeric constraints: ', 'Canonical item constraints: '):
            if constraints['description'].startswith(prefix):
                embedded = parse_json(constraints['description'][len(prefix):])
                if isinstance(embedded, dict):
                    constraints = {**embedded, **constraints}
                break
    def shallow(value):
        return {k:value[k] for k in ASSERTIONS if isinstance(value, dict) and k in value
                and (not isinstance(value[k], (dict, list)) or k in {'type','enum','const'})}
    local = shallow(constraints)
    if isinstance(constraints, dict) and isinstance(constraints.get('items'), dict):
        item = shallow(constraints['items'])
        if item:
            local['items'] = item
    if decision['kind'] == 'COUNT':
        local = dict(type='integer', minimum=decision['min_count'], maximum=decision['max_count'])
    if local:
        lines.append('Restrictions: ' + exact_json(local))
    matching = {k:decision[k] for k in ('matching_schema','matching_values','matching_field','total_items') if k in decision}
    if matching:
        lines.append('Matching requirement: ' + exact_json(matching))
    lines.extend(str(option.index) + ': ' + exact_json(option.value) for option in lowered.question.options)
    return '\n'.join(lines)


def short_ack(decision, lowered, answer):
    value = next(option.value for option in lowered.question.options if option.index == answer)
    return 'Selected ' + decision['path'] + ' = ' + exact_json(value) + '\n'


class ContextAdmission:
    def __init__(self, artifact, capacity, case, tokenizer, context_limit, *,
                 mode='sequential', model_id='', schema_context='include'):
        if mode not in {'sequential', 'independent'}:
            raise ValueError('UNKNOWN_CONTEXT_MODE')
        if type(context_limit) is not int or context_limit < 1:
            raise ValueError('INVALID_CONTEXT_LIMIT')
        self.mode, self.limit, self.case = mode, context_limit, deepcopy(case)
        self.profile = EncodingProfile(tokenizer)
        self.tokenizer = tokenizer
        self.messages = adapt_context(build_context(case['task'], case.get('source', ''), case['schema'],
                                                    schema_context=schema_context), model_id)
        # Split only at our own new turn. Fixed framing/source is encoded exactly
        # once. Runtime uses these SAME segments, never retokenizes sampled history.
        marker = '__CONTEXT_ADMISSION_QUESTION__'
        while any(marker in m['content'] for m in self.messages):
            marker += '_'
        initial = deepcopy(self.messages)
        initial[-1]['content'] += '\n\n' + marker
        options = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False, date_string='09 Nov 2026')
        first = tokenizer.apply_chat_template(initial, **options)
        if first.count(marker) != 1:
            raise ValueError('CONTEXT_CHAT_FRAMING_UNSUPPORTED')
        before, after = first.split(marker)
        self.prefix = tokenizer.encode(before, add_special_tokens=False)
        self.first_suffix = tokenizer.encode(after, add_special_tokens=False)
        following = tokenizer.apply_chat_template([dict(role='user', content='context'),
            dict(role='assistant', content='__CONTEXT_LAST_ANSWER__'), dict(role='user', content=marker)], **options)
        suffix = following.split('__CONTEXT_LAST_ANSWER__', 1)[1]
        before, after = suffix.split(marker)
        self.turn_prefix = tokenizer.encode(before, add_special_tokens=False)
        self.turn_suffix = tokenizer.encode(after, add_special_tokens=False)
        self.wrapping = max(len(self.first_suffix), len(self.turn_prefix) + len(self.turn_suffix))
        nodes = list(_metadata_nodes(case['schema'])) + list(_metadata_nodes(artifact))
        self.description_bytes = max((len(_leading_description(n['description']).encode())
            for n in nodes if isinstance(n.get('description'), str)), default=0)
        maximum = max((n.get('completion_max_bytes', 0) for n in nodes), default=0)
        # Native count/length bounds may be derived, rather than literal source
        # assertions. Their decimal representations fit in the document bound.
        atom = max(len(str(maximum)), len('false'), len('"integer"'))
        self.restriction_sizes = {}
        for key in ASSERTIONS:
            candidates = [len(exact_json(n[key]).encode()) for n in nodes if key in n]
            if key == 'enum':
                candidates.extend(len(exact_json(n['values']).encode()) for n in nodes if n.get('op') == 'finite')
            if key == 'type':
                candidates.append(len(exact_json(['null','boolean','integer','number','string','array','object']).encode()))
            self.restriction_sizes[key] = max([atom] + candidates)
        self.constraint_bytes = len('Restrictions: {}') + sum(len(exact_json(k).encode()) + 2 + n
                                                               for k,n in self.restriction_sizes.items())
        self.index_bytes = len(str(max(0, capacity-1)))
        self.rows = []
        plan = lower_context_plan(artifact, capacity)
        costs = fold_cost(plan, self._cost)
        needed = (len(self.prefix) + (costs.max_tokens if mode == 'sequential' else costs.peak_tokens)) if costs.max_holes else 0
        self.certificate = dict(version=VERSION, status='admitted' if needed < context_limit else 'rejected',
            rejection_scope='execution_configuration', context_mode=mode, required_context_tokens=needed,
            context_limit=context_limit, initial_prefix_tokens=len(self.prefix),
            maximum_holes=costs.max_holes, maximum_path_tokens=costs.max_tokens,
            maximum_independent_hole_tokens=costs.peak_tokens, per_hole_bounds=self.rows,
            bound_kind='conservative-all-executions-upper-bound', source_truncated=False,
            identity=digest(dict(artifact=artifact, case=case, profile=self.profile.identity,
                                 mode=mode, schema_context=schema_context, version=VERSION)),
            tokenizer_profile=self.profile.identity, prompt_byte_expansion=self.profile.factor)
        if needed >= context_limit:
            raise ContextAdmissionError(self.certificate)

    def _cost(self, hole):
        # Cost lowering already applies the native literal/dispatch codecs.
        # A user enum object may itself have a field called serialized_json.
        values = [len(exact_json(option).encode()) for option in hole.options]
        if hole.option_count and not values:
            if hole.role != 'contains_count':
                raise ValueError('CONTEXT_MENU_BOUND_UNAVAILABLE: ' + hole.role)
            values = None
            menu_bytes = hole.option_count * (self.index_bytes + 3 + len('{"matching_items":}') + len(str(hole.node['max_items'])))
            maximum_option = len('{"matching_items":}') + len(str(hole.node['max_items']))
        else:
            menu_bytes = sum(n + self.index_bytes + 3 for n in values)
            maximum_option = max(values, default=0)
        # One newline per component, even if a component is absent at runtime.
        matching_bytes = 0
        if hole.role in {'contains_count', 'contains_partition'}:
            # The native menu's values are small, but interpreting them also
            # needs the matching rule. Preserve that information in the prompt.
            matching_bytes = len('Matching requirement: {}\n')
            for key in ('matching_schema', 'matching_values', 'matching_field'):
                if key in hole.node:
                    matching_bytes += len(exact_json(key).encode()) + len(exact_json(hole.node[key]).encode()) + 2
            if 'values' in hole.node:
                matching_bytes += len('"matching_values":,') + len(exact_json(hole.node['values']).encode())
            matching_bytes += len('"total_items":,') + len(str(hole.node.get('max_items', 0)))
        state_bytes = 0
        if hole.role in {'additional_field_presence','additional_field_key','additional_key_domain'}:
            declared = hole.node.get('declared_keys', [e['key'] for e in hole.node.get('required_keys', [])])
            # Native canonical key wire allowance already includes JSON quoting
            # and escaping. All declared names are blocked, even omitted slots.
            state_bytes = (len('Handled/reserved field names: \n') + len(exact_json(declared).encode())
                + hole.node['completion_max_properties'] * (hole.node['completion_max_key_bytes'] + 1))
        restrictions = 0 if hole.kind in {'CHOICE','PRESENCE'} else self.constraint_bytes
        if hole.kind in {'LIST_VALUE','OPTIONAL_VALUE'}:
            restrictions += self.constraint_bytes + len(',"items":{}')
        question_bytes = (len('Field: ') + hole.path_max_bytes + 1 + len(STEMS[hole.kind].encode()) + 1
                          + max((len(v.encode()) for v in ROLES.values()), default=0) + 1
                          + self.description_bytes + 1 + restrictions + 1 + menu_bytes + matching_bytes + state_bytes)
        ack_bytes = len('Selected  = \n') + hole.path_max_bytes + maximum_option if hole.option_count else 0
        prompt_tokens = self.profile.bound(question_bytes)
        # Charge the acknowledgment to the choice producing it, although emitted
        # before the next question. Overcharging the final choice is conservative.
        ack_tokens = self.profile.bound(ack_bytes) if ack_bytes and self.mode == 'sequential' else 0
        row = dict(path=hole.path, kind=hole.kind, role=hole.role,
                   path_max_bytes=hole.path_max_bytes, question_max_bytes=question_bytes,
                   question_tokens=prompt_tokens, acknowledgment_tokens=ack_tokens,
                   answer_tokens=hole.answer_tokens, framing_tokens=self.wrapping)
        self.rows.append(row)
        return prompt_tokens + ack_tokens + hole.answer_tokens + self.wrapping

    def prompt_ids(self, question, previous_ids):
        question_ids = self.tokenizer.encode(question, add_special_tokens=False)
        if previous_ids is None or self.mode == 'independent':
            return self.prefix + question_ids + self.first_suffix
        return list(previous_ids) + self.turn_prefix + question_ids + self.turn_suffix

    def check_call(self, ids, allowance):
        if len(ids) + allowance >= self.limit or len(ids) + allowance > self.certificate['required_context_tokens']:
            raise RuntimeError('CONTEXT_CERTIFICATE_INVARIANT_VIOLATION')
