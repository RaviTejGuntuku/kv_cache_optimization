"""Handwritten completed-value checks for Uniswap token-list assertions."""
import json
import re
from .structured_generation_session import ManualConstraintDeadEnd


def string(v,lo=0,hi=None):
    return isinstance(v,str) and len(v)>=lo and (hi is None or len(v)<=hi)

def number(v):
    return not isinstance(v,bool) and isinstance(v,(int,float))

def integer(v,lo,hi=None):
    return number(v) and (isinstance(v,int) or v.is_integer()) and v>=lo and (hi is None or v<=hi)

def pattern(v,p,lo,hi):
    return string(v,lo,hi) and re.search(p,v) is not None

def tagid(v):
    return pattern(v,r'^[\w]+$',1,10)

def extensionid(v):
    return pattern(v,r'^[\w]+$',1,40)

def primitive(v):
    return v is None or isinstance(v,bool) or number(v) or string(v,1,42)

def extension(v,depth=2):
    if primitive(v): return True
    return depth>0 and isinstance(v,dict) and len(v)<=10 and all(extensionid(k) and extension(x,depth-1) for k,x in v.items())

def extensionmap(v):
    return isinstance(v,dict) and len(v)<=10 and all(extensionid(k) and extension(x) for k,x in v.items())

def tagdefinition(v):
    return isinstance(v,dict) and set(v)=={'name','description'} and pattern(v['name'],r'^[ \w]+$',1,20) and pattern(v['description'],r'^[ \w\.,:]+$',1,200)

def version(v):
    return isinstance(v,dict) and set(v)=={'major','minor','patch'} and all(integer(x,0) for x in v.values())

def token(v):
    if not isinstance(v,dict) or not {'chainId','address','decimals','name','symbol'}<=v.keys() or not v.keys()<={'chainId','address','decimals','name','symbol','logoURI','tags','extensions'}: return False
    if not integer(v['chainId'],1) or not integer(v['decimals'],0,255): return False
    if not pattern(v['address'],r'^0x[a-fA-F0-9]{40}$',0,None): return False
    if not string(v['name'],0,40) or not (v['name']=='' or re.search(r'^[ \S+]+$',v['name'])): return False
    if not string(v['symbol'],0,20) or not (v['symbol']=='' or re.search(r'^\S+$',v['symbol'])): return False
    if 'logoURI' in v and not string(v['logoURI']): return False
    if 'tags' in v and not (isinstance(v['tags'],list) and len(v['tags'])<=10 and all(tagid(x) for x in v['tags'])): return False
    return 'extensions' not in v or extensionmap(v['extensions'])

def tokens(v):
    return isinstance(v,list) and 1<=len(v)<=10000 and all(token(x) for x in v)

def tokenmap(v):
    return isinstance(v,dict) and 1<=len(v)<=10000 and all(token(x) for x in v.values())

def keywords(v):
    return isinstance(v,list) and len(v)<=20 and all(pattern(x,r'^[\w ]+$',1,20) for x in v) and len(set(v))==len(v)

def tags(v):
    return isinstance(v,dict) and len(v)<=20 and all(tagid(k) and tagdefinition(x) for k,x in v.items())

def check_component(kind,text):
    value=json.loads(text)
    if kind=='name': valid=pattern(value,r'^[\w ]+$',1,30)
    elif kind in ['timestamp','logoURI']: valid=string(value)
    elif kind=='version': valid=version(value)
    elif kind=='tokens': valid=tokens(value)
    elif kind=='tokenMap': valid=tokenmap(value)
    elif kind=='keywords': valid=keywords(value)
    elif kind=='tags': valid=tags(value)
    else: valid=True
    if not valid:
        raise ManualConstraintDeadEnd('handwritten-case25',[kind],'Completed component violates its handwritten formal assertions')
    return value
