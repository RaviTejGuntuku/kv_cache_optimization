"""Case 45's handwritten ClinVar record subquery, with native LMQL constraints."""
import json
import lmql
from .manual_lmql_primitives import JSON_PATTERNS, json_value

P45 = dict(JSON_PATTERNS, BOOLEAN='true|false', INTEGER=r'-?(0|[1-9][0-9]*)',
    STATUS='"(Error|Success)"', PROCESSING='"(In processing|Success|Error|Partial success)"',
    RELEASE='"(Released|Partial released|Not released)"')

@lmql.query
async def records45(KIND, SEEN, PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        P = P45
        stack = [('record_tail', ('root', list(SEEN)))] if KIND == 'root_tail' else [('array', ('submission' if KIND == 'submissions' else 'deletion', 1))] if KIND in ('submissions', 'deletions') else [(KIND, None)]
        while stack:
            kind, data = stack.pop()
            if kind == 'literal':
                "{data}"
            elif kind == 'scalar':
                "[SCALAR]" where REGEX(SCALAR, P[data])
            elif kind == 'any':
                ANY = json_value(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                "{ANY}"
            elif kind == 'array':
                element, minimum = data
                "[["
                if minimum == 0:
                    "[EMPTY]" where REGEX(EMPTY, P['ARRAY_FIRST'])
                else:
                    EMPTY = ''
                if EMPTY != ']':
                    stack.extend([('array_tail', element), (element, None)])
            elif kind == 'array_tail':
                "[END]" where REGEX(END, P['ARRAY_NEXT'])
                if END == ',':
                    stack.extend([('array_tail', data), (data, None)])
            elif kind == 'record_tail':
                record, seen = data
                "[END]" where REGEX(END, P['OBJECT_NEXT'])
                if END == ',':
                    stack.append(('record_key', (record, seen)))
            elif kind == 'record_key':
                record, seen = data
                "[KEY]" where REGEX(KEY, P['STRING']) and not KEY in seen
                seen = seen + [KEY]
                decoded = json.loads(KEY)
                ":"
                stack.append(('record_tail', (record, seen)))
                if record == 'deletion' and decoded == 'identifiers':
                    stack.append(('deletion_ids', None))
                elif record == 'submission' and decoded == 'identifiers':
                    stack.append(('submission_ids', None))
                elif record in ('deletion', 'submission') and decoded == 'processingStatus':
                    stack.append(('scalar', 'STATUS'))
                elif record in ('deletion', 'submission') and decoded == 'errors':
                    stack.append(('array', ('error', 0)))
                elif record == 'error' and decoded == 'input':
                    stack.append(('array', ('input', 0)))
                elif record == 'error' and decoded == 'output':
                    stack.append(('output', None))
                elif record == 'output' and decoded == 'errors':
                    stack.append(('array', ('message', 1)))
                elif record == 'root' and decoded == 'submissions':
                    stack.append(('array', ('submission', 1)))
                elif record == 'root' and decoded == 'deletions':
                    stack.append(('array', ('deletion', 1)))
                elif record == 'root' and decoded in ('totalDeleteCount', 'totalDeleted', 'totalDeleteErrors', 'totalDeleteSuccess'):
                    stack.append(('scalar', 'INTEGER'))
                elif (record == 'deletion' and decoded in ('deleteDate', 'deleteStatus')) or (record == 'submission' and decoded in ('clinvarAccessionVersion', 'releaseDate', 'releaseStatus')) or (record == 'deletion_ids' and decoded in ('clinvarAccession', 'clinvarLocalKey')) or (record == 'submission_ids' and decoded in ('clinvarAccession', 'clinvarLocalKey', 'localID', 'localKey')) or (record == 'input' and decoded in ('field', 'value')) or (record == 'message' and decoded == 'userMessage'):
                    stack.append(('scalar', 'STRING'))
                else:
                    stack.append(('any', None))
            else:
                # Required members are emitted in fixed order. Optional known members
                # and arbitrary extras remain model-selected in record_key above.
                "{{"
                if kind in ('deletion', 'submission'):
                    '"identifiers":'
                    ids = 'deletion_ids' if kind == 'deletion' else 'submission_ids'
                    stack.extend([('record_tail', (kind, ['"identifiers"', '"processingStatus"'])),
                        ('scalar', 'STATUS'), ('literal', ',"processingStatus":'), (ids, None)])
                elif kind in ('deletion_ids', 'submission_ids'):
                    key = 'clinvarAccession' if kind == 'deletion_ids' else 'clinvarLocalKey'
                    spelling = json.dumps(key)
                    "{spelling}:"
                    stack.extend([('record_tail', (kind, [spelling])), ('scalar', 'STRING')])
                elif kind == 'error':
                    '"input":'
                    stack.extend([('record_tail', (kind, ['"input"', '"output"'])), ('output', None),
                        ('literal', ',"output":'), ('array', ('input', 0))])
                elif kind == 'output':
                    '"errors":'
                    stack.extend([('record_tail', (kind, ['"errors"'])), ('array', ('message', 1))])
                elif kind == 'message':
                    '"userMessage":'
                    stack.extend([('record_tail', (kind, ['"userMessage"'])), ('scalar', 'STRING')])
                elif kind == 'input':
                    "[EMPTY]" where REGEX(EMPTY, P['OBJECT_FIRST'])
                    if EMPTY != '}':
                        stack.append(('record_key', (kind, [])))
        return context.prompt[start:]
    """
