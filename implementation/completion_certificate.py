"""Static finite-construction bounds and mask inventory for strict preparation.

This pass does not prove arbitrary JSON Schema satisfiability: it consumes the
compiler's typed-plan wire format and preserves its branches. Unknown operators
are rejected rather than silently assigned an optimistic bound. C++ execution
must enforce the attached local bounds; the returned root limit is derived.
"""
from copy import deepcopy
from collections import Counter, deque
import hashlib
import struct

from implementation.run_semantic_tasks import exact_json, parse_json

VERSION = 'schema-completion-v1'
DEFAULT_POLICY = dict(max_value_bytes=256, max_items=16, max_properties=16,
                      max_key_bytes=128, max_recursive_calls=128, max_json_depth=3)
BACKEND_MAX_BYTES = 100000000


class CompletionUncertified(ValueError):
    code = 'COMPLETION_UNCERTIFIED'

    def __init__(self, message, path='#'):
        super().__init__(message)
        self.path = path


class NoInstanceWithinLimits(CompletionUncertified):
    code = 'NO_INSTANCE_WITHIN_LIMITS'


class ResourceCapacityUnavailable(CompletionUncertified):
    code = 'RESOURCE_CAPACITY_UNAVAILABLE'


def policy_values(policy=None):
    result = dict(DEFAULT_POLICY)
    if policy:
        unknown = set(policy) - set(result)
        if unknown:
            raise ValueError('Unknown completion policy keys: ' + ', '.join(sorted(unknown)))
        result.update(policy)
    if any(type(v) is not int or v < 0 for v in result.values()):
        raise ValueError('Completion policy bounds must be nonnegative integers')
    if result['max_value_bytes'] < 2 or result['max_key_bytes'] < 2:
        raise ValueError('Value/key wire limits must allow JSON quoting')
    return result


def bound_schema(schema, policy=None):
    """Preserve schema semantics; apply finite defaults to lowered plans only.

    Rewriting predicates (if, not, oneOf, contains, or referenced definitions)
    can create instances invalid under the original schema. The compatibility
    helper therefore validates the policy and returns an unchanged deep copy.
    """
    policy_values(policy)
    return deepcopy(schema)


def _wire_size(value):
    return len(exact_json(value).encode('utf-8'))


def _dfa_histogram(node, maximum, saturation):
    transitions, accepting = node['transitions'], node['accepting']
    if not transitions or len(transitions) != len(accepting):
        raise CompletionUncertified('Invalid DFA shape')
    current = [0] * len(transitions)
    current[0] = 1
    # Several bytes can reach the same state. Preserve their multiplicity while
    # performing one saturated addition per destination rather than per byte.
    edges = [Counter(target for target in row if target >= 0) for row in transitions]
    counts = []
    for _ in range(maximum + 1):
        counts.append(min(saturation, sum(c for c, yes in zip(current, accepting) if yes)))
        nxt = [0] * len(current)
        for q, count in enumerate(current):
            if not count:
                continue
            for target, multiplicity in edges[q].items():
                if target >= len(nxt):
                    raise CompletionUncertified('Invalid DFA transition')
                nxt[target] = min(saturation, nxt[target] + count * multiplicity)
        # This recurrence is deterministic. An unchanged complete state vector
        # is a fixed point, so every remaining length has the same exact capped
        # count. Equal accepted totals alone would not justify this shortcut.
        if nxt == current:
            counts.extend([counts[-1]] * (maximum + 1 - len(counts)))
            break
        current = nxt
    return counts


def _dfa_maximum_length(node):
    """Longest accepted wire, or None for an infinite productive language."""
    edges = [{q for q in row if q >= 0} for row in node['transitions']]
    reverse = [set() for _ in edges]
    for p, targets in enumerate(edges):
        for q in targets:
            reverse[q].add(p)
    productive = {q for q, yes in enumerate(node['accepting']) if yes}
    queue = deque(productive)
    while queue:
        for p in reverse[queue.popleft()]:
            if p not in productive:
                productive.add(p); queue.append(p)
    reachable = {0}; queue = deque([0])
    while queue:
        for q in edges[queue.popleft()]:
            if q not in reachable:
                reachable.add(q); queue.append(q)
    active = productive & reachable
    indegree = {q: len(reverse[q] & active) for q in active}
    queue = deque(q for q in active if indegree[q] == 0)
    distance = {0: 0}; visited = 0
    while queue:
        p = queue.popleft(); visited += 1
        for q in edges[p] & active:
            distance[q] = max(distance.get(q, 0), distance.get(p, 0) + 1)
            indegree[q] -= 1
            if not indegree[q]:
                queue.append(q)
    if visited != len(active):
        return None
    return max((distance[q] for q in active if node['accepting'][q]), default=0)


def certify_artifact(artifact, policy=None):
    """Return transformed artifact, finite bounds, and all mask-domain descriptors.

    A native loader must still check artifact invariants. Tokenizer reachability
    and available mask implementations are separately checked by AOT linking.
    """
    limits = policy_values(policy)
    result = deepcopy(artifact)
    if result.get('version') not in ('value-plan-v31', 'value-plan-v32', 'value-plan-v33', 'value-plan-v34'):
        raise CompletionUncertified('Unsupported artifact version')
    schema_mode = (result.get('compilation_mode') == 'schema_preserving'
                   and result.get('max_output_bytes') is None)
    if not schema_mode and result.get('max_output_bytes') != BACKEND_MAX_BYTES:
        raise CompletionUncertified('Strict certification requires compilation at the native ceiling; smaller compilation may have pruned alternatives')
    if result.get('compilation_limit_failures'):
        raise CompletionUncertified('Compiler discarded alternatives at its implementation ceiling')
    if ('max_recursive_calls' in result and
            result['max_recursive_calls'] != limits['max_recursive_calls']):
        raise CompletionUncertified('Recursive-call policy differs from compiled expansion; recompile with the requested policy')
    lowering_limits = result.get('completion_lowering_limits', {})
    if not isinstance(lowering_limits, dict) or any(
            key not in ('max_value_bytes', 'max_items', 'max_properties', 'max_key_bytes') or value != limits[key]
            for key, value in lowering_limits.items()):
        raise CompletionUncertified('Completion policy differs from compiler-local lowering limits; recompile with the requested policy')
    native, syntax, counts, choice_sizes = {}, {}, set(), set()
    max_exclusions = 0
    procedures, procedure_bounds, remap = [], [], {}

    def record(spec, shape=None):
        native[exact_json(spec)] = spec
        if shape is not None:
            syntax[exact_json(shape)] = shape

    def choices(n):
        if n < 1:
            raise NoInstanceWithinLimits('Empty finite choice domain')
        choice_sizes.add(n)
        return int(n > 1)

    def bounded_count(node):
        lo = node.get('min_items', 0)
        hi = node.get('max_items')
        hi = max(lo, limits['max_items']) if hi is None else hi
        if type(lo) is not int or type(hi) is not int or lo < 0 or hi < lo:
            raise NoInstanceWithinLimits('Array length cannot fit declared local bound')
        node['max_items'] = hi
        counts.add((lo, hi))
        return lo, hi, int(lo != hi)

    def finish(node, upper, holes):
        if upper < node.get('min_bytes', 0):
            raise NoInstanceWithinLimits('Local byte bound excludes every value')
        # This is an analytic upper bound, not a buffer allocation or a schema
        # acceptance threshold. A large possible document need not be emitted.
        node['completion_max_bytes'] = upper
        node['completion_max_holes'] = holes
        return node, upper, holes

    def dfa(node, cap=None):
        maximum = node.get('max_bytes')
        maximum = max(node['min_bytes'], limits['max_value_bytes']) if maximum is None else maximum
        if cap is not None:
            maximum = min(maximum, cap)
        if maximum < node['min_bytes']:
            raise NoInstanceWithinLimits('DFA has no witness within local wire bound')
        node['max_bytes'] = maximum
        shape = node.get('shape')
        if shape is not None and 'schema_json' in node:
            schema = parse_json(node['schema_json'])
        else:
            schema = {'type': 'string' if node['op'] == 'string_dfa' else
                      'integer' if node.get('integer') else 'number'}
        record(dict(kind='dfa', byte_dfa=dict(transitions=node['transitions'], accepting=node['accepting']),
                    max_value_bytes=maximum), schema)
        return maximum

    json_calls = {}

    def bounded_json(depth):
        # Shared child-first procedures avoid duplicating a full branching tree.
        # Depth bounds only unconstrained JSON subtrees; schema predicates remain unchanged.
        if depth in json_calls:
            return deepcopy(json_calls[depth])
        child = bounded_json(depth - 1) if depth else None
        variants = [
            ('number', deepcopy(result['unconstrained_number'])),
            ('string', dict(op='string', min_chars=0, max_chars=None, min_bytes=2)),
            ('boolean', dict(op='finite', values=[False, True], min_bytes=4)),
            ('null', dict(op='finite', values=[None], min_bytes=4)),
            ('array', dict(op='array', min_items=0,
                           max_items=limits['max_items'] if depth else 0,
                           item=child, min_bytes=2)),
            ('object', dict(op='object', slots=[], open=bool(depth), declared_keys=[],
                            additional_value=child, min_bytes=2)),
        ]
        branches = []
        uppers, holes = [], []
        for typ, variant in variants:
            plan, upper, count = visit(variant)
            branches.append(dict(option={'type': typ}, plan=plan))
            uppers.append(upper); holes.append(count)
        plan, upper, count = finish(dict(op='union', branches=branches, min_bytes=1),
                                    max(uppers), choices(len(branches)) + max(holes))
        ident = len(procedures)
        procedures.append(plan); procedure_bounds.append((upper, count))
        call = dict(op='call', procedure=ident, min_bytes=1,
                    completion_max_bytes=upper, completion_max_holes=count,
                    _completion_internal_call=True)
        json_calls[depth] = call
        return deepcopy(call)

    def visit(node):
        nonlocal max_exclusions
        node = deepcopy(node)
        op = node.get('op')
        if op == 'canonical_dfa' and node.get('contains_array', False):
            if lowering_limits.get('max_items') != limits['max_items']:
                raise CompletionUncertified(
                    'Canonical array domain lacks matching compiler-bound count policy; '
                    'recompile the original schema with the requested policy')
        if op == 'call':
            old = node.get('procedure')
            if type(old) is not int or old < 0:
                raise CompletionUncertified('Invalid procedure call')
            if node.pop('_completion_internal_call', False):
                return finish(node, *procedure_bounds[old])
            if old in remap:
                ident = remap[old]
            else:
                raise CompletionUncertified('Procedure graph must be acyclic and child-first')
            if ident >= len(procedure_bounds):
                raise CompletionUncertified('Forward/recursive wire procedure reference')
            node['procedure'] = ident
            return finish(node, *procedure_bounds[ident])
        if op == 'json':
            call = bounded_json(limits['max_json_depth'])
            call.pop('_completion_internal_call', None)
            return call, call['completion_max_bytes'], call['completion_max_holes']
        if op in ('finite', 'literal_choices'):
            values = node['values'] if op == 'finite' else node['wires']
            n = len(values)
            upper = max((_wire_size(v) if op == 'finite' else len(v.encode('utf-8')) for v in values), default=0)
            return finish(node, upper, choices(n))
        if op == 'number':
            cap = limits['max_value_bytes']
            record(dict(kind='number', integer=node['integer'], max_value_bytes=cap),
                   {'type': 'integer' if node['integer'] else 'number'})
            return finish(node, cap, 1)
        if op == 'string':
            high = node.get('max_chars')
            cap = max(limits['max_value_bytes'], 2 + 6 * node['min_chars']) if high is None else 2 + 6 * high
            record(dict(kind='string', min_chars=node['min_chars'], max_chars=high,
                        max_value_bytes=cap), {'type': 'string'})
            return finish(node, cap, 1)
        if op in ('string_dfa', 'number_dfa', 'canonical_dfa'):
            return finish(node, dfa(node), 1)
        if op in ('union', 'dispatch'):
            branches = []
            maxima, holes = [], []
            for branch in node['branches']:
                child, upper, h = visit(branch['plan'])
                branches.append(dict(branch, plan=child)); maxima.append(upper); holes.append(h)
            node['branches'] = branches
            return finish(node, max(maxima, default=0), choices(len(branches)) + max(holes, default=0))
        if op in ('array', 'tuple'):
            lo, hi, count_holes = bounded_count(node)
            if op == 'array':
                if node['item'] is None:
                    if hi != 0:
                        raise CompletionUncertified('Missing array item plan')
                    return finish(node, 2, 0)
                child, upper, holes = visit(node['item']); node['item'] = child
                return finish(node, 2 + max(0, hi - 1) + hi * upper, count_holes + hi * holes)
            transformed = [visit(p) for p in node['prefix']]
            node['prefix'] = [p for p, _, _ in transformed]
            tail = visit(node['tail']) if node['tail'] is not None else None
            node['tail'] = tail[0] if tail else None
            if hi > len(transformed) and tail is None:
                raise CompletionUncertified('Tuple length exceeds available item plans')
            selected = transformed[:hi]
            extra = max(0, hi - len(selected))
            return finish(node, 2 + max(0, hi - 1) + sum(v for _, v, _ in selected) + extra * (tail[1] if tail else 0),
                          count_holes + sum(h for _, _, h in selected) + extra * (tail[2] if tail else 0))
        if op in ('object', 'counted_object'):
            total, holes = 2, 0
            for slot in node['slots']:
                child, upper, h = visit(slot['plan']); slot['plan'] = child
                total += _wire_size(slot['name']) + 2 + upper
                holes += h + int(not slot['required'])
                if not slot['required']:
                    choices(2)
            if node['slots']:
                total -= 1
            if node.get('open'):
                child, upper, h = visit(node['additional_value'])
                node['additional_value'] = child
                maximum = max(len(node['slots']), limits['max_properties'])
                keycap = limits['max_key_bytes']
                node['completion_max_properties'] = maximum
                node['completion_max_key_bytes'] = keycap
                # Conservative bound includes all named slots and maximum extras.
                total += maximum * (keycap + 2 + upper)
                holes += maximum * (2 + h) + 1
                choices(2)
                max_exclusions = max(max_exclusions, len(node['declared_keys']) + maximum)
                record(dict(kind='string', min_chars=0, max_chars=None, max_value_bytes=keycap), {'type': 'string'})
            return finish(node, total, holes)
        if op == 'object_merge':
            total, holes = 2, 0
            for part in node['parts']:
                child, upper, h = visit(part['plan']); part['plan'] = child
                total += max(0, upper - 2) + 1; holes += h
            return finish(node, total, holes)
        if op in ('unique_array', 'matching_array'):
            lo, hi, count_holes = bounded_count(node)
            values = node['values']
            if not values and hi:
                raise NoInstanceWithinLimits('Empty collection value domain')
            choices(max(1, len(values))); choices(hi + 1)
            upper = max(map(_wire_size, values), default=0)
            return finish(node, 2 + max(0, hi - 1) + hi * upper, count_holes + 1 + hi)
        if op in ('partitioned_array', 'distinct_matching_array'):
            lo, hi, count_holes = bounded_count(node)
            child_names = ('matching_item', 'other_item') if op == 'partitioned_array' else ('matching_domain', 'other_domain')
            uppers, hole_bounds = [], []
            for key in child_names:
                if node[key] is not None:
                    child, upper, h = visit(node[key]); node[key] = child
                    if op == 'distinct_matching_array':
                        upper = child['item']['completion_max_bytes']; h = 1
                    uppers.append(upper); hole_bounds.append(h)
            if hi and not uppers:
                raise NoInstanceWithinLimits('Empty matching partitions')
            choices(2); choices(hi + 1)
            max_exclusions = max(max_exclusions, hi)
            return finish(node, 2 + max(0, hi - 1) + hi * max(uppers, default=0),
                          count_holes + 1 + hi * (1 + max(hole_bounds, default=0)))
        if op == 'distinct_array':
            lo, hi, count_holes = bounded_count(node)
            child, upper, h = visit(node['item']); node['item'] = child
            max_exclusions = max(max_exclusions, hi)
            return finish(node, 2 + max(0, hi - 1) + hi * upper, count_holes + hi)
        if op == 'dictionary':
            required = node.get('required_keys', [])
            prop = node.get('property_counts')
            maximum = prop['maximum'] if prop is not None else max(len(required), limits['max_properties'])
            keycap = max([limits['max_key_bytes']] + [_wire_size(entry['key']) for entry in required])
            for domain in node['domains']:
                longest = _dfa_maximum_length(domain)
                # Finite schema languages retain every key. For unbounded ones,
                # the kth shortest accepted word has length below k * states;
                # include enough capacity for the required distinct keys.
                needed = prop['minimum'] if prop is not None else len(required)
                bound = longest if longest is not None else max(
                    domain['min_key_bytes'], needed * len(domain['transitions']))
                keycap = max(keycap, bound)
            node['completion_max_properties'] = maximum
            node['completion_max_key_bytes'] = keycap
            uppers, hs = [], []
            for domain in node['domains']:
                child, upper, h = visit(domain['value']); domain['value'] = child
                uppers.append(upper); hs.append(h)
                record(dict(kind='dfa', byte_dfa=dict(transitions=domain['transitions'], accepting=domain['accepting']),
                            max_value_bytes=keycap), {'type': 'string'})
                if domain['min_key_bytes'] > keycap:
                    raise CompletionUncertified('Key bound excludes an existing dictionary domain')
            if prop is not None:
                # Recompute exact bounded key capacities AOT rather than retaining
                # histograms that count keys forbidden by the new local cap.
                saturation = max(2, 2 * maximum)
                prop['saturation'] = saturation
                prop['capacities'] = [_dfa_histogram(d, keycap, saturation) for d in node['domains']]
                remaining = {}
                for i, hist in enumerate(prop['capacities']):
                    value_min = node['domains'][i]['value']['min_bytes']
                    for size, n in enumerate(hist):
                        cost = size + 1 + value_min
                        remaining[cost] = min(saturation, remaining.get(cost, 0) + n)
                minimum = 2
                for i, entry in enumerate(required):
                    cost = _wire_size(entry['key']) + 1 + node['domains'][entry['domain']]['value']['min_bytes']
                    if remaining.get(cost, 0) < 1:
                        raise NoInstanceWithinLimits('Required dictionary key exceeds bounded capacity')
                    remaining[cost] -= 1; minimum += cost + int(i > 0)
                need = prop['minimum'] - len(required)
                suffix = 0
                for cost, available in sorted(remaining.items()):
                    take = min(need, available); suffix += take * cost; need -= take
                if need:
                    raise NoInstanceWithinLimits('Insufficient bounded key capacity')
                extra = prop['minimum'] - len(required)
                node['min_bytes'] = minimum + suffix + extra - int(not required and extra > 0)
            choices(2); choices(max(1, len(node['domains'])))
            max_exclusions = max(max_exclusions, maximum)
            return finish(node, 2 + maximum * (keycap + 2 + max(uppers, default=0)),
                          maximum * (3 + max(hs, default=0)) + 1)
        raise CompletionUncertified('Unsupported plan operator for completion: ' + str(op))

    source_procedures = result.get('procedures', [])
    for old_id, body in enumerate(source_procedures):
        transformed, upper, holes = visit(body)
        remap[old_id] = len(procedures)
        procedures.append(transformed); procedure_bounds.append((upper, holes))
    result['plan'], upper, holes = visit(result['plan'])
    if upper > (1 << (8 * struct.calcsize('P'))) - 1:
        raise ResourceCapacityUnavailable('Derived execution metadata exceeds this host integer representation')
    result['procedures'] = procedures
    result['max_output_bytes'] = upper
    domains = dict(native_specs=list(native.values()), syntax_schemas=list(syntax.values()),
                   choice_sizes=sorted(choice_sizes), choice_max=max(choice_sizes, default=0),
                   count_ranges=[list(pair) for pair in sorted(counts)], max_exclusions=max_exclusions)
    certificate = dict(version=VERSION, policy=limits, lowering_limits=lowering_limits, max_document_bytes=upper,
                       max_holes=holes, bound_kind='derived-not-shared-answer-budget',
                       source_artifact_sha256=hashlib.sha256(exact_json(artifact).encode()).hexdigest(),
                       prepared_artifact_sha256=hashlib.sha256(exact_json(result).encode()).hexdigest())
    return dict(artifact=result, certificate=certificate, domains=domains)
