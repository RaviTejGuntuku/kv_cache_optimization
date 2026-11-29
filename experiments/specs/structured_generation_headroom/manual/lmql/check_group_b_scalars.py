"""Pinned upstream derivative checks for handwritten Group B scalar constants."""
import json
from pathlib import Path
from lmql.ops.regex import Regex
HERE=Path(__file__).resolve().parent
SCHEMAS=HERE.parents[2]/'20261108__schema_stress_24/schemas'
count=0

def check(pattern, text):
    global count
    for i in range(len(text)+1):
        d=Regex(pattern).d(text[:i]);count+=1
        assert d is not None and d.fullmatch(text[i:]),(pattern,text,i)

for n in (29,33,34,38,41):
    p=json.loads((HERE/f'benchmark-stress-{n}.patterns.json').read_text())
    s=json.loads((SCHEMAS/f'benchmark-stress-{n}.schema.json').read_text())
    enums={}
    if n==29:
        enums={'BALANCE':s['definitions']['frontendVSType']['properties']['balance']['enum'],
            'PROTOCOL':['http','tcp'],'COLUMN_KIND':['IPAddress','Port']}
        for key,maximum in [('PORT',65535),('SECONDS',86400)]:
            for value in [1,9,10,99,9999,10000,59999,60000,64999,65000,65499,65500,65529,65530,65535,maximum]:
                if value<=maximum:check(p[key],str(value))
            for value in ('0','-1',str(maximum+1),'1.5'):
                assert not Regex(p[key]).fullmatch(value),(key,value)
        for value in ['"x":','"x\\n":']:check(p['MAP_KEY'],value)
    elif n in (33,34):
        enums={key:s['definitions'][definition]['enum'] for key,definition in [
            ('LOCALE','locale'),('PUBLISHING_APP','publishing_app_name'),
            ('RENDERING_APP','rendering_app'),('UPDATE_TYPE','update_type')]}
        for value in ['"/"','"/a"','"/a/"','"/a//b"','"/a%20b"','"/\\n"','"/a\\n"']:
            check(p['ABSOLUTE_PATH'],value)
        for value in ['"00000000-0000-1000-8000-000000000000"','"00000000-0000-1000-8000-000000000000\\n"']:
            check(p['GUID'],value)
        for value in ['null','""','"\\uD800"']:check(p['NULLABLE_STRING'],value)
        for value in ['0','-1','999']:check(p['INTEGER'],value)
    elif n==38:
        enums={'SCALE':['None','ScaleToFill','ScaleToFit','ScaleToFitWidth','ScaleToFitHeight'],'SYMBOL_ERROR':['Ignore','Reset']}
    else:
        enums={'IDENTITY':['DNS-TXT','DNS-DID','DID'],'METHOD':['TOKEN_REGISTRY','DOCUMENT_STORE','DID'],'REVOCATION':['NONE','REVOCATION_STORE','OCSP_RESPONDER']}
    for key,values in enums.items():
        for value in values:check(p[key],json.dumps(value))
    examples = ['""','"a\\u000ab"','"a\\"b"','"a\\\\b"','"\\ud800"'] if n in (38,41) else ['""','"a\\nb"','"a\\"b"','"a\\\\b"','"\\uD800"']
    for value in examples:check(p['STRING'],value)
print('native derivative prefix checks',count)
# $schema is an instance property here, so its dollar sign must be literal.
import re
check('(}|,'+'|,'.join(re.escape('"'+key+'":') for key in ('$schema','activeTheme'))+')',',"$schema":')
print('native derivative prefix checks including literal-dollar property',count)
