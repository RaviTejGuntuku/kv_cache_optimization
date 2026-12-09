"""Sealed, pre-generation mask registry for schema-level completion.

Preparation may be expensive. After sealing, all native transitions and
completion tables already exist; a missing domain is an invariant violation.
"""
from copy import deepcopy
import hashlib
import json
import time

from implementation.completion_certificate import certify_artifact, CompletionUncertified, _dfa_histogram
from implementation.live_comparison import HoleMasks, BaselineMask
from implementation.mask_modes import make_engine, syntax_schema


def key(spec):
    # Only top-level normalization follows; nested DFA tables are read-only.
    spec = dict(spec)
    spec.pop('max_value_bytes', None)
    spec.pop('prepare_exclusions', None)
    if spec.get('min_chars') == 0:
        spec.pop('min_chars')
    if spec.get('max_chars', 1) is None:
        spec.pop('max_chars')
    return json.dumps(spec, sort_keys=True, separators=(',', ':'))


def syntax_shape(decision):
    shape = syntax_schema(decision.get('schema_constraints', {}))
    typ = shape.get('type') or decision.get('canonical_shape')
    if typ == 'json':
        typ = None
    if typ is not None:
        shape['type'] = typ
    if decision.get('role') == 'additional_properties' or decision.get('response_codec') == 'json_object_text':
        shape['type'] = 'object'
    return shape


def semantic_index_spec(capacity):
    """Decimal indices [0,capacity), O(log capacity) DFA, no leading zeroes."""
    bound = str(capacity - 1)
    states, indices = [(0, 0)], {(0, 0): 0}
    transitions, accepting = [], []
    for length, comparison in states:
        row = [-1] * 256
        zero = length == -1
        accepting.append(zero or (length > 0 and (length < len(bound) or comparison <= 0)))
        if not zero and length < len(bound):
            for digit in range(10):
                if length == 0 and digit == 0:
                    target = (-1, 0)
                else:
                    relation = comparison or ((digit > int(bound[length])) - (digit < int(bound[length])))
                    target = (length + 1, relation)
                if target not in indices:
                    indices[target] = len(states)
                    states.append(target)
                row[48 + digit] = indices[target]
        transitions.append(row)
    return dict(kind='dfa', byte_dfa=dict(transitions=transitions, accepting=accepting),
                max_value_bytes=len(bound), prepare_exclusions=True)


class PreparedMasks:
    def __init__(self, compiled, holes, policy, mode, measure, token_policy=None):
        started = time.perf_counter()
        if compiled.get('compilation_limit_failures'):
            raise CompletionUncertified('Compilation encountered a size-limit failure; alternative preservation uncertified')
        linked = certify_artifact(compiled['artifact'], policy)
        self.artifact = linked['artifact']
        self.token_policy = token_policy
        if token_policy:self.artifact['completion_token_policy']=deepcopy(token_policy)
        self.client, self.tokenizer, self.vocab_size = holes.client, holes.tokenizer, holes.vocab_size
        self.registry, self.specs, self.syntax = {}, {}, {}
        self.serial, self.sealed, self.prepare_seconds = 0, False, 0.
        self.max_value_bytes = max([linked['certificate']['policy']['max_value_bytes']] +
                                  [s.get('max_value_bytes', 0) for s in linked['domains']['native_specs']])
        profile = self.client.command(op='vocabulary_profile', id='strict-profile')
        if not profile.get('byte_complete'):
            raise CompletionUncertified('Strict linking requires all 256 single-byte fallback tokens')
        inventory = linked['domains']
        specs = list(inventory['native_specs'])
        from implementation.literal_choice_prompt import literal_inventory, literal_spec
        literal_wires = literal_inventory(self.artifact)
        if literal_wires:
            specs.append(literal_spec(literal_wires))
        # Semantic questions preserve option IDs across repeated item menus.
        # A field can visit distinct plan sites with disjoint menus. The number
        # of sites times the largest menu bounds their union without enumerating
        # execution paths. This is a derived capacity, never a rejection cutoff.
        def plan_sites(node):
            if isinstance(node, dict):
                return int('op' in node) + sum(plan_sites(v) for k, v in node.items()
                    if k not in ('transitions', 'token_transitions', 'values', 'wires'))
            if isinstance(node, list):
                return sum(plan_sites(v) for v in node)
            return 0
        def has_fieldwise(node):
            if isinstance(node, dict):
                return 'field_names' in node or any(has_fieldwise(v) for k,v in node.items() if k not in ('transitions','token_transitions'))
            return isinstance(node,list) and any(has_fieldwise(v) for v in node)
        # Fieldwise canonical records expose presence, array continuation, and
        # scalar/object/array menus even though their old DFA hid those choices.
        if has_fieldwise(self.artifact):
            inventory['choice_max'] = max(3, inventory['choice_max'])
        semantic_capacity = inventory['choice_max'] * max(1, plan_sites(self.artifact))
        if semantic_capacity:
            specs.append(semantic_index_spec(semantic_capacity))
        self.semantic_capacity,self.literal_wires=semantic_capacity,literal_wires
        # Every dynamically filtered menu still uses a contiguous index codec.
        for n in range(1, inventory['choice_max'] + 1):
            specs.append(dict(kind='finite', values=[str(i) for i in range(n)]))
        # Counts can shrink after earlier count/matching decisions. Prepare the
        # full finite family; never compile a newly reached interval lazily.
        count_ranges = set()
        for lo, hi in inventory['count_ranges']:
            count_ranges.update((a, b) for a in range(lo, hi+1) for b in range(a, hi+1))
        for lo, hi in sorted(count_ranges):
            specs.append(dict(kind='count', min_count=lo, max_count=hi))
        # Syntax controls have no value constraints, but use identical finite
        # resource limits. Their native tables are prepared in this phase too.
        specs.extend([dict(kind='string', max_value_bytes=self.max_value_bytes),
                      dict(kind='number', integer=True, max_value_bytes=self.max_value_bytes),
                      dict(kind='number', integer=False, max_value_bytes=self.max_value_bytes)])
        # Open-record key domains use this exact built-in language in the native
        # runtime. Export its graph now, never after generation has started.
        def open_nodes(node):
            if isinstance(node, dict):
                if node.get('op') == 'object' and node.get('open'):
                    yield node
                for child in node.values():
                    yield from open_nodes(child)
            elif isinstance(node, list):
                for child in node:
                    yield from open_nodes(child)
        opens = list(open_nodes(self.artifact))
        if opens:
            graph = self.client.command(op='describe_string_dfa', id='strict-key-language')
            if graph.get('status') != 'ok':
                raise CompletionUncertified(str(graph))
            for node in opens:
                node['completion_key_dfa'] = graph['byte_dfa']
                node['completion_key_capacities'] = [_dfa_histogram(graph['byte_dfa'],
                    node['completion_max_key_bytes'],
                    len(node['declared_keys']) + node['completion_max_properties'] + 1)]
                specs.append(dict(kind='dfa', byte_dfa=graph['byte_dfa'],
                                  max_value_bytes=node['completion_max_key_bytes']))
        def prepare_dictionary_keys(node):
            if isinstance(node, dict):
                if node.get('op') == 'dictionary':
                    node['completion_key_capacities'] = [_dfa_histogram(domain,
                        node['completion_max_key_bytes'], node['completion_max_properties'] + 1)
                        for domain in node['domains']]
                for child in node.values():
                    prepare_dictionary_keys(child)
            elif isinstance(node, list):
                for child in node:
                    prepare_dictionary_keys(child)
        prepare_dictionary_keys(self.artifact)
        for spec in specs:
            signature = key(spec)
            if signature not in self.specs or spec.get('max_value_bytes', 0) > self.specs[signature].get('max_value_bytes', 0):
                self.specs[signature] = deepcopy(spec)
        for index, (signature, spec) in enumerate(self.specs.items()):
            if spec['kind'] == 'dfa':
                spec['prepare_exclusions'] = True
            name = 'strict-domain-' + str(index)
            result = self.client.command(op='compile', id=name, spec=spec)
            if result.get('status') != 'compiled':
                raise CompletionUncertified('Mask linking failed: ' + str(result))
            self.registry[signature] = name
            # Check actual tokenizer reachability before any model call.
            allowance = self._spec_allowance(spec)
            probe = self.client.command(op='start', id='strict-probe', domain=name, max_tokens=allowance)
            if probe.get('status') != 'pending':
                raise CompletionUncertified('No tokenizer completion for domain: ' + str(probe))
            self.client.command(op='cancel', id='strict-probe', generation=probe['generation'])
        if mode == 1 or (mode == 2 and measure):
            shapes = list(inventory['syntax_schemas'])
            shapes += [dict(type=s['type']) for s in inventory['syntax_schemas']
                       if isinstance(s, dict) and s.get('type') in ('object','array','boolean','null')]
            for schema in shapes:
                shape = syntax_schema(schema)
                if shape.get('type') in ('string','number','integer'):
                    continue
                signature = json.dumps(shape, sort_keys=True)
                if signature not in self.syntax:
                    self.syntax[signature] = BaselineMask('xgrammar_any_order', shape, self.tokenizer, self.vocab_size)
        token_proof=None
        if token_policy:
            from implementation.token_completion import certify_tokens
            token_proof=certify_tokens(self,inventory,token_policy)
        seal = self.client.command(op='seal', id='strict-registry')
        if seal.get('status') != 'sealed':
            raise CompletionUncertified(str(seal))
        self.sealed = True
        self.manifest = dict(linked['certificate'], tokenizer_profile=profile, native_domains=len(self.registry),
                             semantic_index_capacity=semantic_capacity, semantic_literal_wires=literal_wires,
                             syntax_domains=len(self.syntax), mask_mode=mode, measure_mass=measure,
                             preparation='sealed-before-first-model-token',
                             domains_sha256=hashlib.sha256(json.dumps(self.specs, sort_keys=True).encode()).hexdigest())
        if token_proof:self.manifest['token_completion']=token_proof
        from implementation.run_semantic_tasks import exact_json
        self.manifest['prepared_artifact_sha256'] = hashlib.sha256(exact_json(self.artifact).encode()).hexdigest()
        self.manifest['source_artifact_sha256'] = hashlib.sha256(exact_json(compiled['artifact']).encode()).hexdigest()
        self.prepare_semantic_codecs()
        self.manifest['prepare_seconds'] = time.perf_counter() - started

    def prepare_semantic_codecs(self):
        """Resolve schema-wide menu descriptions once, before model execution."""
        from implementation.literal_choice_prompt import literal_spec
        capacity = self.manifest['semantic_index_capacity']
        self.semantic_index_wires = tuple(str(i) for i in range(capacity))
        self.semantic_index_domain = self.specs[key(semantic_index_spec(capacity))] if capacity else None
        wires = self.manifest.get('semantic_literal_wires', [])
        self.semantic_literal_inventory = frozenset(wires)
        self.semantic_literal_domain = self.specs[key(literal_spec(wires))] if wires else None

    @staticmethod
    def _spec_allowance(spec):
        if spec['kind'] == 'finite':
            return max(len(v.encode()) for v in spec['values']) + 1
        if spec['kind'] == 'count':
            return len(str(spec['max_count'])) + 1
        return spec['max_value_bytes'] + 1

    def token_allowance(self, decision):
        allowance=self._legacy_token_allowance(decision)
        if self.token_policy:
            from implementation.token_completion import hole_token_limit
            return min(allowance,hole_token_limit(self.token_policy,decision['path']))
        return allowance

    def _legacy_token_allowance(self, decision):
        if decision['kind'] in ('CHOICE','PRESENCE'):
            return len(str(len(decision['options'])-1)) + 1
        if decision['kind'] == 'COUNT':
            return len(str(decision['max_count'])) + 1
        return decision['max_value_bytes'] + 1

    def domain(self, spec):
        signature = key(spec)
        if not self.sealed or signature not in self.registry:
            raise RuntimeError('COMPLETION_INVARIANT_VIOLATION: unprepared mask domain')
        return self.registry[signature]

    def make_native(self, spec, tokens, decision):
        signature = key(spec)
        if not self.sealed or signature not in self.registry:
            raise RuntimeError('COMPLETION_INVARIANT_VIOLATION: unprepared mask domain')
        prepared = self.specs[signature]
        decision = dict(decision)
        if spec['kind'] in ('string','number','dfa'):
            cap = decision.get('max_value_bytes', prepared['max_value_bytes'])
            if cap > prepared['max_value_bytes']:
                raise RuntimeError('COMPLETION_INVARIANT_VIOLATION: byte bound exceeds prepared domain')
            decision['max_value_bytes'] = cap
        return HoleMasks.make_native(self, prepared, tokens, decision)

    def make(self, decision, tokens, allow_semantic_failure=False):
        return HoleMasks.make(self, decision, tokens, allow_semantic_failure=allow_semantic_failure)

    def make_value(self, decision, tokens):
        return HoleMasks.make_value(self, decision, tokens)

    def syntax_mask(self, decision, budget):
        if decision['kind'] in ('CHOICE','PRESENCE','COUNT'):
            spec = dict(kind='number', integer=True, max_value_bytes=self.max_value_bytes)
            return self.make_native(spec, budget, dict(max_value_bytes=self.max_value_bytes)), 'syntax_integer'
        shape = syntax_shape(decision)
        typ = shape.get('type')
        if typ in ('string','number','integer'):
            spec = dict(kind='string' if typ == 'string' else 'number', max_value_bytes=self.max_value_bytes)
            if typ != 'string':
                spec['integer'] = typ == 'integer'
            return self.make_native(spec, budget, dict(max_value_bytes=decision['max_value_bytes'])), 'syntax_' + typ
        signature = json.dumps(shape, sort_keys=True)
        if signature not in self.syntax:
            raise RuntimeError('COMPLETION_INVARIANT_VIOLATION: unprepared syntax mask')
        mask = self.syntax[signature]
        mask.reset()
        return mask, 'syntax_json'

    def make_engine(self, decision, mode, temperature, measure):
        engine = make_engine(self, decision, self.token_allowance(decision), mode,
                             temperature=temperature, measure=measure)
        original = engine.mask
        def mask(logits):
            original(logits)
            if mode == 2:
                import torch
                if not torch.isfinite(logits).any():
                    raise RuntimeError('COMPLETION_INVARIANT_VIOLATION: empty admitted mask')
        engine.mask = mask
        return engine


def prepare_strict(compiled, holes, policy=None, mask_mode=2, measure_mass=True, token_policy=None):
    return PreparedMasks(compiled, holes, policy, mask_mode, measure_mass, token_policy)
