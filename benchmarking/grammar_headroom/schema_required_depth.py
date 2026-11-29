"""Conservative screening estimate of mandatory data depth, not a satisfiability proof.

Used only to curate a schema stress suite. Optional constraints and some dialect
semantics are deliberately incomplete; validate examples with jsonschema.
"""
import math,re
ALL={'object','array','string','integer','number','boolean','null'}
def required_depth(schema):
 def resolve(ref):
  if ref=='#':return schema
  v=schema
  for key in ref[2:].split('/'):v=v[int(key)] if isinstance(v,list) else v[key.replace('~1','/').replace('~0','~')]
  return v
 def depth(nodes,trail=()):
  if len(trail)>40:return 0
  flat=[];pending=list(nodes);expanded=set()
  while pending:
   n=pending.pop()
   if n is False:return math.inf
   if not isinstance(n,dict):continue
   if id(n) in expanded:continue
   expanded.add(id(n));flat.append(n)
   if '$ref'in n:
    try:
     target=resolve(n['$ref'])
     if id(target) in trail:return 0
     pending.append(target)
    except Exception:return 0
   pending.extend(n.get('allOf',[]))
  for n in flat:
   for key in ['oneOf','anyOf']:
    if key in n:
     if len(n[key])>32:return 0
     base=[{k:v for k,v in x.items() if not(x is n and k==key)} for x in flat]
     return min((depth(base+[sub],trail+tuple(id(x) for x in flat)) for sub in n[key]),default=math.inf)
  types=ALL.copy()
  for n in flat:
   if 'type'in n:
    t=n['type'];allowed=set(t if isinstance(t,list) else [t]);allowed|={'integer'} if 'number'in allowed else set();types&=allowed
   if 'const'in n or 'enum'in n:
    values=[n['const']] if 'const'in n else n['enum'];allowed=set()
    for v in values:
     allowed.add('null' if v is None else 'boolean' if isinstance(v,bool) else 'object' if isinstance(v,dict) else 'array' if isinstance(v,list) else 'string' if isinstance(v,str) else 'integer' if isinstance(v,int) else 'number')
    types&=allowed
  if not types:return math.inf
  if types-{'object','array'}:return 0
  nexttrail=trail+tuple(id(x) for x in flat);values=[]
  if 'object'in types:
   required={k for n in flat for k in n.get('required',[]) if isinstance(n.get('required'),list)}
   changed=True
   while changed:
    previous=set(required)
    for n in flat:
     for key in ['dependentRequired','dependencies']:
      for trigger,need in n.get(key,{}).items():
       if trigger in required and isinstance(need,list):required.update(need)
    changed=required!=previous
   result=int(any(n.get('minProperties',0)>0 for n in flat))
   for key in required:
    children=[]
    for n in flat:
     props=n.get('properties',{});patterns=n.get('patternProperties',{});matched=False
     if key in props:children.append(props[key]);matched=True
     for pattern,child in patterns.items():
      try:
       if re.search(pattern,key):children.append(child);matched=True
      except re.error:pass
     if not matched and 'additionalProperties'in n:children.append(n['additionalProperties'])
    result=max(result,1+depth(children,nexttrail))
   values.append(result)
  if 'array'in types:
   minimum=max([n.get('minItems',0) for n in flat]+[0]);result=0
   if minimum:
    for i in range(min(minimum,32)):
     children=[]
     for n in flat:
      items=n.get('items',{});prefix=n.get('prefixItems',items if isinstance(items,list) else [])
      if i<len(prefix):children.append(prefix[i])
      elif not isinstance(items,list):children.append(items)
      elif 'additionalItems'in n:children.append(n['additionalItems'])
     result=max(result,1+depth(children,nexttrail))
   for n in flat:
    if 'contains'in n and n.get('minContains',1)>0:result=max(result,1+depth([n['contains']],nexttrail))
   values.append(result)
  return min(values)
 return depth([schema])
