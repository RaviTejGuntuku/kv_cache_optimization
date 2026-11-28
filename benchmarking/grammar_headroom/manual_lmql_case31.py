"""Handwritten completed-value checks for the matrix-diagram case.

These functions do not load schemas and do not mask/generate/repair text. Native
LMQL generates syntax; a failed check ends the current first attempt.
"""
from .structured_generation_session import ManualConstraintDeadEnd


def fail(keyword, path, message):
    raise ManualConstraintDeadEnd(keyword, path, message)


def obj(x, required, path):
    if not isinstance(x, dict): fail('type', path, 'expected object')
    for key in required:
        if key not in x: fail('required', path + [key], 'missing required member')


def string(x, path):
    if not isinstance(x, str): fail('type', path, 'expected string')


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def integer(x):
    return number(x) and x % 1 == 0 and x >= 0


def array(x, path, minimum=0):
    if not isinstance(x, list): fail('type', path, 'expected array')
    if len(x) < minimum: fail('minItems', path, 'array is too short')


def strings(x, path):
    array(x, path)
    for i, value in enumerate(x): string(value, path + [i])


def transforms(x, path):
    array(x, path)
    for i, value in enumerate(x):
        p = path + [i]
        obj(value, ('type',), p)
        string(value['type'], p + ['type'])


def associated(x, path):
    obj(x, ('name',), path)
    string(x['name'], path + ['name'])
    if 'transforms' in x: transforms(x['transforms'], path + ['transforms'])


def data_item(x, path):
    associated(x, path)
    inline = all(key in x for key in ('rownames', 'colnames', 'values'))
    inline = inline and isinstance(x['rownames'], list) and all(isinstance(v, str) for v in x['rownames'])
    inline = inline and isinstance(x['colnames'], list) and all(isinstance(v, str) for v in x['colnames'])
    inline = inline and isinstance(x['values'], list) and len(x['values']) >= 1 and all(isinstance(v, list) for v in x['values'])
    url = isinstance(x.get('url'), str)
    source = isinstance(x.get('source'), str)
    if sum((inline, url, source)) != 1:
        fail('oneOf', path, 'data item must match exactly one inline/URL/source alternative')


def layout(x, path):
    if x is not None and not integer(x): fail('type/minimum', path, 'expected null or integer >= 0')


def canvas(x, path):
    obj(x, ('width', 'height', 'padding'), path)
    for key in ('width', 'height'): layout(x[key], path + [key])
    p = path + ['padding']; pad = x['padding']
    obj(pad, ('left', 'right', 'top', 'bottom'), p)
    for key in ('left', 'right', 'top', 'bottom'): layout(pad[key], p + [key])


def scale(x, path, kind):
    obj(x, ('type', 'domain', 'range'), path)
    wanted = 'linear' if kind == 'z' else 'ordinal'
    if x['type'] != wanted: fail('enum', path + ['type'], 'unexpected scale type')
    if kind in ('x', 'y'):
        if x['range'] != ('width' if kind == 'x' else 'height'): fail('enum', path + ['range'], 'unexpected scale range')
        array(x['domain'], path + ['domain'])
        for i, value in enumerate(x['domain']):
            if not integer(value): fail('type/minimum', path + ['domain', i], 'expected integer >= 0')
    elif kind == 'color':
        array(x['domain'], path + ['domain'])
        strings(x['range'], path + ['range'])
    else:
        for key in ('domain', 'range'):
            value = x[key]; p = path + [key]
            obj(value, ('min', 'max'), p)
            for bound in ('min', 'max'):
                item = value[bound]
                if key == 'domain':
                    if item is not None and not number(item): fail('type', p + [bound], 'expected null or number')
                elif not number(item) or not 0 <= item <= 1:
                    fail('minimum/maximum', p + [bound], 'expected number in [0,1]')


def mark(x, path):
    obj(x, ('type', 'data', 'properties'), path)
    if x['type'] != 'rect': fail('enum', path + ['type'], 'expected rect')
    if 'name' in x: string(x['name'], path + ['name'])
    associated(x['data'], path + ['data'])
    props = x['properties']; p = path + ['properties']
    obj(props, ('fill', 'fillOpacity'), p)
    for key, wanted in (('fill', 'color'), ('fillOpacity', 'z')):
        value = props[key]; q = p + [key]
        obj(value, ('scale', 'field'), q)
        if value['scale'] != wanted: fail('enum', q + ['scale'], 'unexpected mark scale')
        if value['field'] is not None and not isinstance(value['field'], str) and not number(value['field']): fail('type', q + ['field'], 'expected string, number or null')


def check31(key, x):
    p = [key]
    if key == 'data':
        array(x, p, 1)
        for i, value in enumerate(x): data_item(value, p + [i])
    elif key == 'canvas': canvas(x, p)
    elif key == 'scales':
        obj(x, ('x', 'y', 'z', 'color'), p)
        for kind in ('x', 'y', 'z', 'color'): scale(x[kind], p + [kind], kind)
    elif key == 'axes':
        obj(x, ('x', 'y'), p)
        for axis in ('x', 'y'):
            q = p + [axis]; obj(x[axis], ('scale', 'label'), q)
            for field in ('scale', 'label'): string(x[axis][field], q + [field])
    elif key == 'marks':
        array(x, p, 1)
        for i, value in enumerate(x): mark(value, p + [i])
    elif key == 'legend':
        obj(x, ('fill', 'fillOpacity'), p)
        for field in ('fill', 'fillOpacity'):
            q = p + [field]; obj(x[field], ('label',), q)
            string(x[field]['label'], q + ['label'])
    elif key == 'brushes':
        obj(x, (), p)
        for field in ('x', 'y'):
            if field in x:
                q = p + [field]; obj(x[field], ('data',), q)
                associated(x[field]['data'], q + ['data'])
    elif key == 'settings':
        obj(x, (), p)
        for field in ('autoResize', 'autoUpdate'):
            if field in x and not isinstance(x[field], bool): fail('type', p + [field], 'expected boolean')
        if 'interactions' in x:
            q = p + ['interactions']; value = x['interactions']; obj(value, (), q)
            for field in ('brushable','brushableCols','brushableRows','resizable','sortableCols','sortableRows'):
                if field in value and not isinstance(value[field], bool): fail('type', q + [field], 'expected boolean')
        if 'transitions' in x:
            q = p + ['transitions']; value = x['transitions']; obj(value, (), q)
            if 'duration' in value and not number(value['duration']): fail('type', q + ['duration'], 'expected number')
