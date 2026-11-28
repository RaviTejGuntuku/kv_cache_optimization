"""Frozen first-attempt schema protocol; independent scoring and explicit filling."""
import copy
import hashlib
import json
import re

from jsonschema.validators import validator_for

MODELS = [
    dict(id='Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218'),
    dict(id='Qwen/Qwen3-14B', revision='40c069824f4251a91eefaf281ebe4c544efd3e18'),
    dict(id='mistralai/Mistral-7B-Instruct-v0.3', revision='c170c708c41dac9275d15a8fff4eca08d52bab71'),
    dict(id='mistralai/Mistral-Small-24B-Instruct-2501', revision='9527884be6e5616bdd54de542f9ae13384489724'),
]
SETTINGS = [dict(id=f'd{d}-s{s}', constrained=bool(d), structure=bool(s))
            for s in [0, 1] for d in [0, 1]]
PILOT_TASKS = ['benchmark-stress-20', 'benchmark-stress-10',
               'benchmark-stress-12', 'benchmark-stress-12']


class StudyFailure(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def integer_value(value):
    # JSON Schema treats 1.0 as an integer-valued number, but never treats true
    # as integer 1. Control indices follow that same rule.
    return type(value) is int or (type(value) is float and value.is_integer())


def grid(tasks, phase):
    assigned=any(t.get('pilot_models') for t in tasks)
    return [dict(model=m, task=t, setting=s,
                 attempt_id=hashlib.sha256(f"{m['id']}:{t['task_id']}:{s['id']}".encode()).hexdigest()[:24])
            for i, m in enumerate(MODELS) for t in tasks
            if phase == 'full' or (m['id'] in t.get('pilot_models',[]) if assigned else t['task_id'] == PILOT_TASKS[i])
            for s in SETTINGS]


def worker_grid(tasks, phase, worker, workers, task_ids=None):
    if workers<1 or not 0<=worker<workers:
        raise ValueError('Invalid worker index/count')
    ids=[t['task_id'] for t in tasks] if task_ids is None else task_ids
    if len(set(ids))!=len(ids) or not set(ids)<=set(t['task_id'] for t in tasks):
        raise ValueError('Unknown or duplicate task IDs')
    if phase=='pilot' and task_ids is not None:
        raise ValueError('Pilot uses its fixed complete grid')
    costs={t['task_id']:t.get('metrics',{}).get('reachable_schema_nodes',1)+
           10*t.get('metrics',{}).get('conditional_sites',0)+2*t.get('metrics',{}).get('choice_sites',0)
           for t in tasks}
    loads=[0]*workers;counts=[0]*workers;assignment={}
    capacity=(len(ids)+workers-1)//workers
    for tid in sorted(ids,key=lambda tid:(-costs[tid],tid)):
        slot=min((i for i in range(workers) if counts[i]<capacity),key=lambda i:(loads[i],i))
        assignment[tid]=slot;loads[slot]+=costs[tid];counts[slot]+=1
    models={m['id']:i%workers for i,m in enumerate(MODELS)}
    return [c for c in grid(tasks,phase) if c['task']['task_id'] in ids and
            (models[c['model']['id']] if phase=='pilot' else assignment[c['task']['task_id']])==worker]


def strip_fences(text):
    match = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n?```\s*', text, re.DOTALL | re.IGNORECASE)
    return match[1] if match else text


def parse_json(text):
    def object_pairs(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError('Duplicate object key: ' + k)
            result[k] = v
        return result
    def bad_constant(value):
        raise ValueError('Non-JSON constant: ' + value)
    return json.loads(strip_fences(text), object_pairs_hook=object_pairs, parse_constant=bad_constant)


def score(text, schema):
    try:
        instance = parse_json(text)
    except (ValueError, TypeError) as exc:
        message = str(exc)
        escape = isinstance(exc, json.JSONDecodeError) and (
            'Invalid \\escape' in message or 'Invalid \\u' in message or 'Invalid control character' in message)
        return dict(status='escape_value_error' if escape else 'schema_error',
                    json_syntax_ok=False, schema_ok=False, errors=[dict(kind='json_parse', message=message)])
    errors = [dict(validator=e.validator, message=e.message, path=list(e.path), schema_path=list(e.schema_path))
              for e in validator_for(schema)(schema).iter_errors(instance)]
    return dict(status='schema_error' if errors else 'valid', json_syntax_ok=True,
                schema_ok=not errors, errors=errors)


def compiler_schema(schema):
    """Remove format annotations only at schema positions, never property names."""
    maps = {'properties', 'patternProperties', 'definitions', '$defs', 'dependentSchemas'}
    singles = {'additionalProperties', 'additionalItems', 'items', 'contains', 'not', 'if', 'then', 'else', 'propertyNames', 'unevaluatedProperties', 'unevaluatedItems'}
    arrays = {'allOf', 'anyOf', 'oneOf', 'prefixItems'}
    def visit(node):
        if not isinstance(node, dict):
            return copy.deepcopy(node)
        result = {}
        for key, value in node.items():
            if key == 'format':
                continue
            if key in maps:
                value = {k:visit(v) for k,v in value.items()}
            elif key in singles:
                value = [visit(v) for v in value] if isinstance(value, list) else visit(value)
            elif key in arrays:
                value = [visit(v) for v in value]
            result[key] = copy.deepcopy(value)
        return result
    return visit(schema)


class StructureFiller:
    """Model chooses controls/values; Python serializes structure. No retries.

    ask(local_schema, purpose, path, partial) returns the first generated JSON value.
    This is a declared subset constructor, not an arbitrary-schema solver. Branch
    exclusion, uniqueness and other parent constraints remain final-validator checks.
    """
    def __init__(self, schema, ask, max_nodes=512):
        self.schema, self.ask, self.max_nodes = schema, ask, max_nodes
        self.nodes = 0
        self.decisions = []
        self.fixed_values = 0
        self.partial = None

    def resolve(self, ref):
        if not ref.startswith('#/'):
            raise StudyFailure('unsupported_schema', 'Filler only supports local JSON-pointer references')
        node = self.schema
        for part in ref[2:].split('/'):
            key = part.replace('~1', '/').replace('~0', '~')
            node = node[int(key)] if isinstance(node, list) else node[key]
        return node

    def expand(self, nodes, partial=None, complete=False):
        result = []
        for node in nodes:
            if node is False:
                raise StudyFailure('filler_control_failure', 'Selected an impossible schema branch')
            if node is True:
                continue
            if '$ref' in node:
                siblings = {} if any(d in self.schema.get('$schema', '') for d in ['draft-04', 'draft-06', 'draft-07']) else {k:v for k,v in node.items() if k != '$ref'}
                result.extend(self.expand([self.resolve(node['$ref']), siblings], partial, complete))
                continue
            # Flatten conjunctions once; retaining their original children here
            # would reintroduce an already selected alternative on expansion.
            result.append({k:v for k,v in node.items() if k != 'allOf'})
            result.extend(self.expand(node.get('allOf', []), partial, complete))
            if 'if' in node and isinstance(partial, dict):
                triggers = set(node['if'].get('properties', {})) | set(node['if'].get('required', []))
                if complete or triggers <= partial.keys():
                    condition = self.local([node['if']])
                    branch = 'then' if validator_for(condition)(condition).is_valid(partial) else 'else'
                    result.extend(self.expand([node.get(branch, {})], partial, complete))
        return result

    def local(self, nodes):
        # Original references retain their root scope; annotations are not assertions.
        return dict(**{k:self.schema[k] for k in ['$schema', 'definitions', '$defs'] if k in self.schema},
                    allOf=nodes)

    def choose(self, schema, purpose, path):
        value = self.ask(schema, purpose, list(path), self.partial)
        self.decisions.append(dict(purpose=purpose, path=list(path), value=copy.deepcopy(value), schema=schema))
        return value

    def build(self):
        return self.value([self.schema], ())

    def value(self, original, path):
        self.nodes += 1
        if self.nodes > self.max_nodes or len(path) > 64:
            raise StudyFailure('incomplete', 'Filler node/depth safety limit')
        nodes = self.expand(original)
        # Select alternatives once. Final validation still checks exact oneOf semantics.
        while any('oneOf' in n or 'anyOf' in n for n in nodes):
            for i, node in enumerate(nodes):
                key = next((k for k in ['oneOf', 'anyOf'] if k in node), None)
                if key:
                    branches = node[key]
                    choice = self.choose(dict(type='integer', minimum=0, maximum=len(branches)-1,
                                              description='Choose one zero-based branch index. Alternatives in order: '+json.dumps(branches)), key+'_branch', path)
                    if not integer_value(choice) or not 0 <= choice < len(branches):
                        raise StudyFailure('filler_control_failure', 'Invalid branch index')
                    choice = int(choice)
                    nodes = self.expand(nodes[:i]+[{k:v for k,v in node.items() if k != key}, branches[choice]]+nodes[i+1:])
                    break
        for node in nodes:
            if 'const' in node or len(node.get('enum', [])) == 1:
                self.fixed_values += 1
                return copy.deepcopy(node['const'] if 'const' in node else node['enum'][0])
        types = None
        for node in nodes:
            if 'type' in node:
                available = node['type'] if isinstance(node['type'], list) else [node['type']]
                types = set(available) if types is None else types & set(available)
        if types is None:
            if any('properties' in n or 'required' in n for n in nodes):
                types = {'object'}
            elif any('items' in n for n in nodes):
                types = {'array'}
        if types == {'object'}:
            return self.object(nodes, nodes, path)
        if types == {'array'}:
            minimum = max([n.get('minItems', 0) for n in nodes]+[0])
            limits = [n['maxItems'] for n in nodes if 'maxItems' in n]
            control = dict(type='integer', minimum=minimum, description='Number of array entries to construct; return only an integer.')
            if limits:
                control['maximum'] = min(limits)
            length = self.choose(control, 'array_length', path)
            if not integer_value(length) or length < 0:
                raise StudyFailure('filler_control_failure', 'Invalid array length')
            length = int(length)
            if length > self.max_nodes:
                raise StudyFailure('incomplete', 'Array exceeds node safety limit')
            result = []
            self.attach(path, result)
            for i in range(length):
                children = []
                for n in nodes:
                    items = n.get('items', {})
                    prefix = n.get('prefixItems', items if isinstance(items, list) else [])
                    children.append(prefix[i] if i < len(prefix) else n.get('additionalItems', {}) if isinstance(items, list) else items)
                result.append(None)
                result[i] = self.value(children, path+(i,))
            return result
        # Primitive values, untyped schemas, and mixed container/scalar unions are
        # model-generated JSON values, never replaced with validator-approved values.
        return self.choose(self.local(nodes), 'value', path)

    def attach(self, path, value):
        if not path:
            self.partial = value
        else:
            parent = self.partial
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value

    def object(self, original, nodes, path):
        result = {}
        self.attach(path, result)
        known = {k for n in nodes for k in n.get('properties', {})}
        required = list(dict.fromkeys(k for n in nodes for k in n.get('required', [])))
        def permitted(key):
            for n in nodes:
                props=n.get('properties',{})
                matches=[sub for pattern,sub in n.get('patternProperties',{}).items() if re.search(pattern,key)]
                if props.get(key) is False or any(sub is False for sub in matches):
                    return False
                if key not in props and not matches and n.get('additionalProperties') is False:
                    return False
            return True
        optional = sorted(k for k in known-set(required) if permitted(k))
        minimum_extra=max([max(0,n.get('minProperties',0)-len(required)) for n in nodes]+[0])
        dynamic=minimum_extra>len(optional) and all(n.get('additionalProperties',True) is not False or n.get('patternProperties') for n in nodes)
        extra = []
        # Canonical required-field template: allowed extra properties are not an
        # obligation to invent keys. Only ask when a property-count rule needs
        # more keys than the required fields/conditional expansion supplies.
        if minimum_extra:
            if not optional and not dynamic:
                raise StudyFailure('filler_control_failure','No permitted extra keys can satisfy minProperties')
            names = dict(type='string') if dynamic else dict(type='string', enum=optional)
            control = dict(type='array', items=names)
            control['description'] = ('Return EXTRA property-name strings only, never the object itself. '
                'Required keys are inserted automatically and must NOT be returned: '+json.dumps(required)+
                '. Known optional keys: '+json.dumps(optional)+
                '. Property-name patterns: '+json.dumps([p for n in nodes for p in n.get('patternProperties', {})])+
                '. Return [] if no extra keys are necessary.')
            control['minItems'] = minimum_extra
            maxima = [max(0, n['maxProperties']-len(required)) for n in nodes if 'maxProperties' in n]
            if not dynamic:
                maxima.append(len(optional))
            if maxima:
                control['maxItems'] = min(maxima)
            extra = self.choose(control, 'extra_object_keys', path)
            if not isinstance(extra, list) or any(not isinstance(k, str) for k in extra) or len(extra) != len(set(extra)) or set(extra)&set(required):
                raise StudyFailure('filler_control_failure', 'Invalid or duplicate extra object keys')
            if not dynamic and not set(extra) <= set(optional):
                raise StudyFailure('filler_control_failure', 'Unknown optional property')
        pending = required + extra
        while True:
            active = self.expand(original, result, complete=not pending)
            for n in active:
                for key in n.get('required', []):
                    if key not in result and key not in pending:
                        pending.append(key)
            if not pending:
                return result
            key = pending.pop(0)
            children = []
            for n in active:
                props, patterns = n.get('properties', {}), n.get('patternProperties', {})
                matches = [sub for pattern, sub in patterns.items() if re.search(pattern, key)]
                if key in props:
                    children.append(props[key])
                children.extend(matches)
                if key not in props and not matches and 'additionalProperties' in n:
                    children.append(n['additionalProperties'])
            result[key] = None
            result[key] = self.value(children, path+(key,))
