"""Hand-authored native LMQL for conditional media records, case42."""
import json
import re
import lmql
from .manual_lmql_primitives import (JSON_PATTERNS, json_value, CHAR,
    STRING_UNIT_OR_END, LOW_SURROGATE_OR_END, END_QUOTE)
from .structured_generation_session import ManualConstraintDeadEnd
from pathlib import Path
P42=dict(JSON_PATTERNS)
P42.update(json.loads((Path(__file__).resolve().parents[2]/'experiments/specs/structured_generation_headroom/manual/lmql/benchmark-stress-42.patterns.json').read_text()))

@lmql.query
async def nonempty42(MAXIMUM, PREFIX=None):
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
            valid = decoded == chr(10)
            for char in decoded:
                if not char.isspace():
                    valid = True
            if MAXIMUM is not None and count >= MAXIMUM:
                high = bool(decoded) and 55296 <= ord(decoded[-1]) <= 56319
                if not valid:
                    raise ManualConstraintDeadEnd('manual_lmql42', ['string'], 'String reached maxLength without satisfying decoded nonwhitespace pattern')
                unit_pattern = LOW_SURROGATE_OR_END if high else END_QUOTE
            elif not valid and MAXIMUM is not None and count == MAXIMUM - 1:
                unit_pattern = P42['NONWHITESPACE_UNIT']
            elif valid:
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
async def image42(PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        "{END_QUOTE}"
        body = ''
        while True:
            decoded = json.loads('"' + body + '"')
            if decoded.endswith(chr(10)):
                unit_pattern = END_QUOTE
            elif re.search(P42['IMAGE_DECODED'], decoded) is not None:
                unit_pattern = P42['IMAGE_UNIT_OR_END']
            else:
                unit_pattern = P42['IMAGE_UNIT']
            "[UNIT]" where REGEX(UNIT, unit_pattern)
            if UNIT == '"':
                break
            body += UNIT
        return context.prompt[start:]
    """

@lmql.query
async def records42(KIND, PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        P = P42
        stack = [(KIND, None)]
        while stack:
            kind, data = stack.pop()
            if kind == 'literal':
                "{data}"
            elif kind == 'any':
                ANY = json_value(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                "{ANY}"
            elif kind == 'scalar':
                "[SCALAR]" where REGEX(SCALAR, P[data])
            elif kind == 'nonempty':
                TEXT = nonempty42(None, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                "{TEXT}"
            elif kind == 'title':
                TITLE = nonempty42(100, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                "{TITLE}"
            elif kind == 'nullable':
                "[NULL]" where REGEX(NULL, P['NULLABLE'])
                if NULL != 'null':
                    stack.append(data)
            elif kind == 'array':
                element, minimum = data
                "[["
                if minimum:
                    EMPTY = ''
                else:
                    "[EMPTY]" where REGEX(EMPTY, P['ARRAY_FIRST'])
                if EMPTY != ']':
                    stack.extend([('array_tail', element), (element, None)])
            elif kind == 'array_tail':
                "[END]" where REGEX(END, P['ARRAY_NEXT'])
                if END == ',':
                    stack.extend([('array_tail', data), (data, None)])
            elif kind == 'unique':
                "[["
                "[EMPTY]" where REGEX(EMPTY, P['ARRAY_FIRST'])
                if EMPTY != ']':
                    stack.append(('unique_item', (data, [])))
            elif kind == 'unique_item':
                element, seen = data
                if element == 'country':
                    "[VALUE]" where REGEX(VALUE, P['COUNTRY']) and not VALUE in seen
                else:
                    VALUE = nonempty42(None, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                    if VALUE in seen:
                        raise ManualConstraintDeadEnd('manual_lmql42', ['uniqueItems'], 'Repeated completed string in unique array')
                    "{VALUE}"
                seen = seen + [VALUE]
                "[END]" where REGEX(END, P['ARRAY_NEXT'])
                if END == ',':
                    stack.append(('unique_item', (element, seen)))
            elif kind == 'tail':
                record, seen, variant = data
                if record == 'video' and '"profile"' in seen and '"source"' not in seen:
                    end_pattern = P['COMMA']
                else:
                    end_pattern = P['OBJECT_NEXT']
                "[END]" where REGEX(END, end_pattern)
                if END == ',':
                    stack.append(('key', data))
            elif kind == 'key':
                record, seen, variant = data
                "[KEY]" where REGEX(KEY, P['STRING']) and not KEY in seen
                key = json.loads(KEY)
                ":"
                stack.extend([('tail', (record, seen+[KEY], variant)), ('field', (record,key,variant))])
            elif kind == 'field':
                record, key, variant = data
                if record == 'root' and key in ('document_created','description'):
                    stack.append(('nullable', ('scalar','STRING')))
                elif record == 'data' and key in ('description','synopsis','released','studio'):
                    stack.append(('nullable', ('scalar','STRING')))
                elif record == 'data' and key == 'original_title' and variant in ('MOVIE','TVSHOW','EPISODE'):
                    stack.append(('nullable', ('scalar','STRING')))
                elif record == 'data' and key in ('tags','genres','cast','production_countries'):
                    stack.append(('nullable', ('unique','text')))
                elif record == 'data' and key in ('licenses','trailers','images','localizations'):
                    element = 'license' if key == 'licenses' else 'trailer' if key == 'trailers' else 'image' if key == 'images' else 'localization'
                    stack.append(('nullable', ('array',(element,0))))
                elif record == 'data' and key == 'main_video' and variant in ('MOVIE','EPISODE'):
                    stack.append(('nullable', ('video',None)))
                elif record == 'license' and key in ('start','end'):
                    stack.append(('nullable', ('scalar','STRING')))
                elif record == 'license' and key == 'countries':
                    stack.append(('unique','country'))
                elif record in ('video','trailer') and key in ('source','profile'):
                    stack.append(('nonempty',None))
                else:
                    stack.append(('any',None))
            elif kind == 'item':
                '{{"type":[TYPE]' where REGEX(TYPE, P['TYPE'])
                variant = json.loads(TYPE)
                ',"external_id":'
                EXTERNAL = nonempty42(None, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                "{EXTERNAL}"
                ',"data":'
                stack.extend([('tail',('item',['"type"','"external_id"','"data"'],None)), ('data',variant)])
            elif kind == 'data':
                "{{"
                seen = []
                tasks = []
                if data in ('MOVIE','TVSHOW','EPISODE'):
                    seen.append('"title"')
                    tasks.extend([('literal','"title":'), ('title',None)])
                if data in ('SEASON','EPISODE'):
                    tasks.extend([('literal',(',' if tasks else '')+'"index":'), ('scalar','INDEX'), ('literal',',"parent_external_id":'), ('nonempty',None)])
                    seen.extend(['"index"','"parent_external_id"'])
                stack.append(('tail',('data',seen,data)))
                stack.extend(reversed(tasks))
            elif kind == 'license':
                '{{[FIRST]:' where REGEX(FIRST,P['LICENSE_FIRST'])
                stack.extend([('tail',('license',[FIRST],None)), ('field',('license',json.loads(FIRST),None))])
            elif kind == 'trailer':
                '{{"source":'
                SOURCE = nonempty42(None, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                "{SOURCE}"
                stack.append(('tail',('trailer',['"source"'],None)))
            elif kind == 'image':
                '{{"path":'
                PATH = image42(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                "{PATH}"
                ',"type":[TYPE]' where REGEX(TYPE,P['IMAGE_TYPE'])
                stack.append(('tail',('image',['"path"','"type"'],None)))
            elif kind == 'localization':
                '{{"language_tag":[LANGUAGE]' where REGEX(LANGUAGE,P['STRING'])
                stack.append(('tail',('localization',['"language_tag"'],None)))
            elif kind == 'video':
                "{{"
                "[EMPTY]" where REGEX(EMPTY,P['OBJECT_FIRST'])
                if EMPTY != '}':
                    stack.append(('key',('video',[],None)))
            elif kind == 'items':
                stack.append(('array',('item',1)))
            elif kind == 'root_tail':
                stack.append(('tail',('root',['"name"','"items"'],None)))
        return context.prompt[start:]
    """
