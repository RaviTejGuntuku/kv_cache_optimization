"""Explicit benchmark reinterpretation, not a legacy-dialect adapter.

Only dialect declarations at schema locations change. Literal instance data and
assertion keywords retain their original values. Callers retain the source schema.
"""
import copy

URI = 'https://json-schema.org/draft/2020-12/schema'
MAPS = {'properties', 'patternProperties', '$defs', 'definitions', 'dependentSchemas', 'dependencies'}
SINGLES = {'items', 'additionalItems', 'additionalProperties', 'contains',
           'propertyNames', 'if', 'then', 'else', 'not', 'unevaluatedProperties',
           'unevaluatedItems', 'contentSchema'}
LISTS = {'allOf', 'anyOf', 'oneOf', 'prefixItems'}


def reinterpret(schema):
    declarations = []
    def visit(value, path):
        if not isinstance(value, dict):
            return copy.deepcopy(value)
        result = copy.deepcopy(value)
        if '$schema' in value:
            declarations.append({'path': path, 'declared_dialect': value['$schema']})
            result['$schema'] = URI
        for key, child in value.items():
            at = path + '/' + key
            if key in MAPS and isinstance(child, dict):
                result[key] = {name: visit(sub, at + '/' + name.replace('~', '~0').replace('/', '~1'))
                               for name, sub in child.items()}
            elif key in SINGLES:
                # Legacy tuple syntax stays a list and will fail 2020-12 schema checking.
                result[key] = ([visit(sub, at + '/' + str(i)) for i, sub in enumerate(child)]
                               if isinstance(child, list) else visit(child, at))
            elif key in LISTS and isinstance(child, list):
                result[key] = [visit(sub, at + '/' + str(i)) for i, sub in enumerate(child)]
        return result
    effective = visit(schema, '#')
    if isinstance(effective, dict):
        effective['$schema'] = URI
    return effective, declarations
