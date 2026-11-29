"""Native open-root tail with completed-value enforcement for case37."""
import json
import lmql
from .manual_lmql_primitives import JSON_PATTERNS,json_value
from .manual_lmql_checks_c import check37_primary,check37_foreign,check37_missing
from .structured_generation_session import ManualConstraintDeadEnd

@lmql.query
async def tail37(PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        P = JSON_PATTERNS
        seen = ['"fields"']
        while True:
            "[END]" where REGEX(END,P['OBJECT_NEXT'])
            if END == '}':
                break
            "[KEY]" where REGEX(KEY,P['STRING']) and not KEY in seen
            seen.append(KEY)
            ":"
            VALUE = json_value(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
            "{VALUE}"
            key = json.loads(KEY)
            valid = True
            if key == 'primaryKey':
                valid = check37_primary(VALUE)
            elif key == 'foreignKeys':
                valid = check37_foreign(VALUE)
            elif key == 'missingValues':
                valid = check37_missing(VALUE)
            if not valid:
                raise ManualConstraintDeadEnd('manual_lmql37', [key], 'Completed optional field violates handwritten Table Schema assertions')
        return context.prompt[start:]
    """
