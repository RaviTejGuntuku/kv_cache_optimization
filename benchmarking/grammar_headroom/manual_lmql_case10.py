"""Handwritten Azure Edge records and completed-value checks; no schema interpreter."""
import json
import re
import lmql
from .manual_lmql_primitives import JSON_PATTERNS, json_object, object_tail
from .structured_generation_session import ManualConstraintDeadEnd

P10 = dict(JSON_PATTERNS, STATUS='"(running|stopped)"',
    RESTART='"(never|on-(failure|unhealthy)|always)"')


def need(condition, keyword, path, message):
    if not condition:
        raise ManualConstraintDeadEnd(keyword, path, message)


def record(v, required, allowed, path):
    need(isinstance(v, dict), 'type', path, 'object required')
    need(set(required).issubset(v), 'required', path, 'missing required field')
    if allowed is not None:
        need(set(v).issubset(allowed), 'additionalProperties', path, 'unexpected property')


def string(v, path):
    need(isinstance(v, str), 'type', path, 'string required')


def integer(v, path, low=None, high=None):
    # The frozen source is draft-04: this oracle's integer checker excludes floats.
    is_int = type(v) is int
    need(is_int, 'type', path, 'integer required; booleans are not integers')
    if low is not None:
        need(v >= low, 'minimum', path, 'below minimum')
    if high is not None:
        need(v <= high, 'maximum', path, 'above maximum')


def enum(v, values, path):
    need(v in values, 'enum', path, 'not an allowed enum value')


def match(v, pattern, path):
    string(v, path)
    need(re.search(pattern, v) is not None, 'pattern', path, 'pattern did not match decoded string')


def settings10(v, path):
    record(v, ['image'], None, path)
    string(v['image'], path+['image'])
    for key, value in v.items():
        if key != 'image':
            need(re.search(r'^(createoptions|createOptions)[0-9]*$', key) is not None,
                 'additionalProperties', path+[key], 'not a createOptions property')
            string(value, path+[key])
    # contentMediaType is nonasserting in this draft-04 source.


def env10(v, path):
    record(v, [], None, path)
    for key, value in v.items():
        need(re.search(r'^[^\+#$\s\.]+$', key) is not None,
             'additionalProperties', path+[key], 'environment name does not match pattern')
        record(value, ['value'], ['value'], path+[key])
        need(type(value['value']) in (int, float, str, bool), 'type', path+[key,'value'],
             'environment value must be number, string or boolean')


def module10(v, kind, path):
    required = ['type','settings'] if kind=='agent' else ['type','settings','status','restartPolicy']
    allowed = required+['env','imagePullPolicy']
    if kind!='agent':
        allowed += ['startupOrder']
    if kind=='user':
        allowed += ['version']
    record(v, required, allowed, path)
    enum(v['type'], ['docker'], path+['type'])
    settings10(v['settings'], path+['settings'])
    if 'status' in v:
        enum(v['status'], ['running','stopped'], path+['status'])
    if 'restartPolicy' in v:
        enum(v['restartPolicy'], ['never','on-failure','on-unhealthy','always'], path+['restartPolicy'])
    if 'env' in v:
        env10(v['env'], path+['env'])
    if 'imagePullPolicy' in v:
        enum(v['imagePullPolicy'], ['never','on-create'], path+['imagePullPolicy'])
    if 'startupOrder' in v:
        integer(v['startupOrder'], path+['startupOrder'], 0, 4294967295)
    if 'version' in v:
        string(v['version'], path+['version'])


def runtime_settings10(v, path):
    record(v, [], ['minDockerVersion','loggingOptions','registryCredentials'], path)
    for key in ['minDockerVersion','loggingOptions']:
        if key in v:
            string(v[key], path+[key])
    if 'registryCredentials' in v:
        record(v['registryCredentials'], [], None, path+['registryCredentials'])
        for name, credential in v['registryCredentials'].items():
            where = path+['registryCredentials',name]
            need(re.search(r'^[^\.\$# ]+$', name) is not None, 'additionalProperties', where, 'invalid registry name')
            record(credential, ['username','password','address'], ['username','password','address'], where)
            string(credential['username'], where+['username'])
            string(credential['password'], where+['password'])
            match(credential['address'], r'^[^\s]+$', where+['address'])


def modules10(v, path):
    record(v, [], None, path)
    for name, module in v.items():
        need(re.search(r'^[a-zA-Z0-9_-]+$', name) is not None,
             'additionalProperties', path+[name], 'invalid module name')
        module10(module, 'user', path+[name])


def routes10(v, path):
    record(v, [], None, path)
    for name, route in v.items():
        where = path+[name]
        need(re.search(r'^[^\.\$# ]+$', name) is not None, 'additionalProperties', where, 'invalid route name')
        if isinstance(route, str):
            match(route, r'^.+$', where)
        else:
            record(route, ['route'], ['route','priority','timeToLiveSecs'], where)
            match(route['route'], r'^.+$', where+['route'])
            if 'priority' in route:
                integer(route['priority'], where+['priority'], 0, 9)
            if 'timeToLiveSecs' in route:
                integer(route['timeToLiveSecs'], where+['timeToLiveSecs'], 0, 4294967295)


def hub10(v, path):
    record(v, ['schemaVersion','routes'], ['schemaVersion','routes','storeAndForwardConfiguration'], path)
    string(v['schemaVersion'], path+['schemaVersion'])
    routes10(v['routes'], path+['routes'])
    if 'storeAndForwardConfiguration' in v:
        p = path+['storeAndForwardConfiguration']; value = v['storeAndForwardConfiguration']
        record(value, ['timeToLiveSecs'], ['timeToLiveSecs'], p)
        integer(value['timeToLiveSecs'], p+['timeToLiveSecs'])


def check10(v):
    record(v, ['modulesContent'], ['modulesContent'], [])
    content = v['modulesContent']; path = ['modulesContent']
    record(content, ['$edgeAgent','$edgeHub'], None, path)
    for name, value in content.items():
        where = path+[name]
        if name not in ('$edgeAgent','$edgeHub'):
            need(re.search(r'^[a-zA-Z0-9_-]+$', name) is not None,
                 'additionalProperties', where, 'invalid module configuration name')
        record(value, ['properties.desired'], ['properties.desired'], where)
        desired = value['properties.desired']; p = where+['properties.desired']
        if name == '$edgeAgent':
            record(desired, ['schemaVersion','runtime','systemModules','modules'],
                   ['schemaVersion','runtime','systemModules','modules'], p)
            string(desired['schemaVersion'], p+['schemaVersion'])
            runtime = desired['runtime']; rpath = p+['runtime']
            record(runtime, ['type','settings'], ['type','settings'], rpath)
            enum(runtime['type'], ['docker'], rpath+['type'])
            runtime_settings10(runtime['settings'], rpath+['settings'])
            systems = desired['systemModules']; spath = p+['systemModules']
            record(systems, ['edgeAgent','edgeHub'], ['edgeAgent','edgeHub'], spath)
            module10(systems['edgeAgent'], 'agent', spath+['edgeAgent'])
            module10(systems['edgeHub'], 'hub', spath+['edgeHub'])
            modules10(desired['modules'], p+['modules'])
        elif name == '$edgeHub':
            hub10(desired, p)
        else:
            record(desired, [], None, p)
    return True


@lmql.query
async def settings_record10(PREFIX):
    '''lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        P = P10
        "{PREFIX}"
        '{{"image":[IMAGE]' where REGEX(IMAGE,P['STRING'])
        tail = object_tail(('image',), PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs['max_len'])
        "{tail}"
        text = context.prompt[len(PREFIX):]
        settings10(json.loads(text), ['settings'])
        return text
    '''


@lmql.query
async def module_record10(KIND, PREFIX):
    '''lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        P = P10
        "{PREFIX}"
        '{{"type":"docker","settings":'
        settings = settings_record10(context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs['max_len'])
        "{settings}"
        required = ['type','settings']
        if KIND != 'agent':
            ',"status":[STATUS],"restartPolicy":[RESTART]' where REGEX(STATUS,P['STATUS']) and REGEX(RESTART,P['RESTART'])
            required += ['status','restartPolicy']
        tail = object_tail(tuple(required), PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs['max_len'])
        "{tail}"
        text = context.prompt[len(PREFIX):]
        module10(json.loads(text), KIND, ['systemModules', KIND])
        return text
    '''
