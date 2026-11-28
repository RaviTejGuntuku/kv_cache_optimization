"""Handwritten native LMQL JSON subqueries, shared by manual case programs.

This module contains no schema loader/interpreter and no custom constraints.
Every generated token is constrained by upstream REGEX and membership operators.
"""
import json
import re
import lmql

# Canonical strings: literal ASCII except quote/backslash/controls; lowercase
# Unicode escapes for every non-ASCII code unit and every control. This gives
# one spelling per decoded key, so native key exclusion also prevents aliases.
ASCII = '[' + ''.join(re.escape(chr(c)) for c in [93] + [x for x in range(32, 127) if x not in (34, 45, 92, 93)] + [45]) + ']'
CHAR = '(' + ASCII + r'|\\["\\]|\\u(007f|00[01][0-9a-f]|00[89a-f][0-9a-f]|0[1-9a-f][0-9a-f]{2}|[1-9a-f][0-9a-f]{3}))'
JSON_PATTERNS = {
    'STRING': '"' + CHAR + '*"',
    'STRING_BODY': CHAR + '*"',
    'NUMBER': r'-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?',
    'HEAD': r'[ntf"\[\{0-9-]',
    'UNSIGNED': r'0|[1-9][0-9]*',
    'DIGITS': r'[0-9]*',
    'FRACTION': r'\.[0-9]+|',
    'EXPONENT': r'[eE][+-]?[0-9]+|',
    'ARRAY_NEXT': r'\]|,',
    'OBJECT_NEXT': r',|\}',
    'ARRAY_FIRST': r'\]?',
    'OBJECT_FIRST': r'\}?',
    'MORE': r',?',
}

def canonical_key(value):
    """The same spelling admitted by STRING; serialization only, no validation."""
    parts = []
    for char in value:
        code = ord(char)
        if char in ('"', chr(92)):
            parts.append(chr(92) + char)
        elif code < 32 or code == 127:
            parts.append(chr(92) + 'u' + format(code, '04x'))
        elif code >= 128:
            parts.append(json.dumps(char, ensure_ascii=True)[1:-1])
        else:
            parts.append(char)
    return '"' + ''.join(parts) + '"'


# Iterative native-query control flow is unbounded in JSON nesting and length.
# Stack entries carry only JSON syntax state, not schema descriptors.
@lmql.query
async def json_value(ROOT_HEAD=None, PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        P = JSON_PATTERNS
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        stack = [('value', True)]
        while stack:
            state, data = stack.pop()
            if state == 'literal':
                "{data}"
            elif state == 'value':
                head_pattern = ROOT_HEAD if data and ROOT_HEAD is not None else P['HEAD']
                "[HEAD]" where REGEX(HEAD, head_pattern)
                if HEAD == 'n':
                    "ull"
                elif HEAD == 't':
                    "rue"
                elif HEAD == 'f':
                    "alse"
                elif HEAD == '-' or HEAD.isdigit():
                    if HEAD == '-':
                        "[INTEGER]" where REGEX(INTEGER, P['UNSIGNED'])
                    elif HEAD != '0':
                        "[DIGITS]" where REGEX(DIGITS, P['DIGITS'])
                    "[FRACTION]" where REGEX(FRACTION, P['FRACTION'])
                    "[EXPONENT]" where REGEX(EXPONENT, P['EXPONENT'])
                if HEAD == '"':
                    "[BODY]" where REGEX(BODY, P['STRING_BODY'])
                elif HEAD == '[':
                    "[FIRST]" where REGEX(FIRST, P['ARRAY_FIRST'])
                    if FIRST != ']':
                        stack.extend([('array_tail', None), ('value', None)])
                elif HEAD == '{':
                    "[FIRST]" where REGEX(FIRST, P['OBJECT_FIRST'])
                    if FIRST != '}':
                        stack.append(('object_key', []))
            elif state == 'array_tail':
                "[TAIL]" where REGEX(TAIL, P['ARRAY_NEXT'])
                if TAIL == ',':
                    stack.extend([('array_tail', None), ('value', None)])
            elif state == 'object_key':
                seen = data
                "[KEY]" where REGEX(KEY, P['STRING']) and not KEY in seen
                ":"
                stack.extend([('object_tail', seen + [KEY]), ('value', None)])
            elif state == 'object_tail':
                "[TAIL]" where REGEX(TAIL, P['OBJECT_NEXT'])
                if TAIL == ',':
                    stack.append(('object_key', data))
        return context.prompt[start:]
    """

@lmql.query
async def object_extras(EXCLUDE, PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        P = JSON_PATTERNS
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        seen = [canonical_key(key) for key in EXCLUDE]
        while True:
            "[MORE]" where REGEX(MORE, P['MORE'])
            if MORE == '':
                break
            "[KEY]" where REGEX(KEY, P['STRING']) and not KEY in seen
            seen.append(KEY)
            ":"
            VALUE = json_value(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
            '{VALUE}'
        return context.prompt[start:]
    """

OBJECT_HEAD = r'\{'
ARRAY_HEAD = r'\['
METRIC_HEAD = r'["\[\{0-9-]'

@lmql.query
async def json_object(PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        VALUE = json_value(OBJECT_HEAD, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
        '{VALUE}'
        return VALUE
    """

@lmql.query
async def json_array(PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        VALUE = json_value(ARRAY_HEAD, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
        '{VALUE}'
        return VALUE
    """

@lmql.query
async def json_metric_value(PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        VALUE = json_value(METRIC_HEAD, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
        '{VALUE}'
        return VALUE
    """

JSON_SOURCE = json_value.lmql_code
EXTRAS_SOURCE = object_extras.lmql_code

STRING_UNIT_OR_END = '(' + CHAR + '|"' + ')'
LOW_SURROGATE_OR_END = r'(\\ud[c-f][0-9a-f]{2}|" )'.replace('" ', '"')
END_QUOTE = '"'

@lmql.query
async def bounded_string(MINIMUM, MAXIMUM, PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        "{END_QUOTE}"
        body = ''
        while True:
            decoded = json.loads('"' + body + '"')
            count = len(decoded)
            if MAXIMUM is not None and count >= MAXIMUM:
                high = bool(decoded) and 55296 <= ord(decoded[-1]) <= 56319
                unit_pattern = LOW_SURROGATE_OR_END if high else END_QUOTE
            elif count >= MINIMUM:
                unit_pattern = STRING_UNIT_OR_END
            else:
                unit_pattern = CHAR
            "[UNIT]" where REGEX(UNIT, unit_pattern)
            if UNIT == '"':
                break
            body += UNIT
        return context.prompt[start:]
    """

@lmql.query
async def object_tail(EXCLUDE, PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        P = JSON_PATTERNS
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        seen = [canonical_key(key) for key in EXCLUDE]
        while True:
            "[END]" where REGEX(END, P['OBJECT_NEXT'])
            if END == '}':
                break
            "[KEY]" where REGEX(KEY, P['STRING']) and not KEY in seen
            seen.append(KEY)
            ":"
            VALUE = json_value(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
            '{VALUE}'
        return context.prompt[start:]
    """
