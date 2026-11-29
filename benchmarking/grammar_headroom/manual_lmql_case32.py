"""Handwritten decoded-string checks for the Recommended Sequence schema."""
import json
import re
from .structured_generation_session import ManualConstraintDeadEnd


def checked_string32(text, pattern, path):
    value=json.loads(text)
    if not isinstance(value,str) or re.search(pattern,value) is None:
        raise ManualConstraintDeadEnd('pattern',path,'Decoded string does not match '+pattern)
    return value


def code32(text):
    value=json.loads(text)
    if not isinstance(value,str):
        raise ManualConstraintDeadEnd('type',['yearList','courseList','code'],'String required')
    if re.search(r'^$',value) is not None:
        return 'elective'
    if re.search(r'^\w{4}\s{1}\d{3}$',value) is not None:
        return 'regular'
    raise ManualConstraintDeadEnd('oneOf',['yearList','courseList','code'],
                                 'Code is neither empty/newline elective code nor a regular course code')
