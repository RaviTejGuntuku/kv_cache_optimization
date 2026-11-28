"""Source-preserving, retrospective JSON/schema diagnostics (Mac-side only)."""
import json
import re
import signal
from jsonschema.validators import validator_for
from jsonschema._utils import equal
from benchmarking.grammar_headroom.parser import annotate

REVISION = 'source-diagnostics-v2'
INTERRUPTIONS = {'deadline','position_limit','infrastructure_failure'}


def pointer(parts):
    return ''.join('/'+str(p).replace('~','~0').replace('/','~1') for p in parts)


def reject_constant(value):
    raise ValueError('Non-JSON constant '+value)


DECODER = json.JSONDecoder(parse_constant=reject_constant)


def source_map(text):
    """Map effective last-key-wins instance paths, retaining duplicate occurrences."""
    nodes, keys, occurrences = {}, {}, []
    def ws(i):
        while i<len(text) and text[i] in ' \t\r\n': i+=1
        return i
    def value(i,path):
        i=ws(i); start=i
        if text[i]=='{':
            obj={};i=ws(i+1)
            while text[i]!='}':
                key_start=i;key,i=DECODER.raw_decode(text,i);key_end=i
                i=ws(i);assert text[i]==':';i+=1
                child=path+(key,)
                # Overwritten object subtrees must not leave stale source paths.
                for old in list(nodes):
                    if old[:len(child)]==child: del nodes[old]
                keys[child]=(key_start,key_end)
                obj[key],i=value(i,child)
                occurrences.append({'path':pointer(child),'key_span':(key_start,key_end),'value_span':nodes[child]})
                i=ws(i)
                if text[i]=='}':break
                assert text[i]==',';i=ws(i+1)
            result=obj;i+=1
        elif text[i]=='[':
            result=[];i=ws(i+1)
            while text[i]!=']':
                item,i=value(i,path+(len(result),));result.append(item);i=ws(i)
                if text[i]==']':break
                assert text[i]==',';i=ws(i+1)
            i+=1
        else:result,i=DECODER.raw_decode(text,i)
        nodes[path]=(start,i)
        return result,i
    parsed,end=value(0,())
    if ws(end)!=len(text):raise ValueError('Trailing content')
    return parsed,nodes,keys,occurrences


def location(text,start,end):
    start=max(0,min(start,len(text)));end=max(start,min(end,len(text)))
    return {'char_start':start,'char_end':end,
            'byte_start':len(text[:start].encode('utf-8')),'byte_end':len(text[:end].encode('utf-8')),
            'utf16_start':len(text[:start].encode('utf-16-le'))//2,'utf16_end':len(text[:end].encode('utf-16-le'))//2,
            'line':text.count('\n',0,start)+1,'column':start-text.rfind('\n',0,start)}


def payload_span(text):
    """Recognize wrappers without repairing/extracting arbitrary malformed JSON."""
    match=re.fullmatch(r'\s*```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```\s*',text)
    if match:return match.span(1)
    candidates=[]
    starts=[len(text)-len(text.lstrip())]
    starts += [m.start() for m in re.finditer(r'[\{\[]',text) if m.start() not in starts]
    for start in starts:
        try:_,end=DECODER.raw_decode(text,start)
        except (ValueError,RecursionError):continue
        # Prefix prose only qualifies when a single object/array ends the response.
        if start==starts[0] or (text[start] in '{[' and not text[end:].strip()):
            candidates.append((start,end))
    outer=[s for s in candidates if not any(a<=s[0] and s[1]<=b and (a,b)!=s for a,b in candidates)]
    if len(outer)==1 and (text[:outer[0][0]].strip() or text[outer[0][1]:].strip()):return outer[0]
    return None


def _diagnose(text,finish,schema):
    schema_text=json.dumps(schema,indent=2,ensure_ascii=False)
    result={'revision':REVISION,'schema_text':schema_text,'diagnostics':[], 'scores':{}}
    def diag(kind,message,span,**extra):
        return {'category':kind,'message':message,'source':location(text,*span),
                'detection_stage':'final_validation','earliest_proven_invalid_step':None,**extra}
    if finish in INTERRUPTIONS:
        result.update(outcome='infrastructure_failure',message='Interrupted; no completed-response score')
        return result
    span=payload_span(text)
    base=span[0] if span else 0;payload=text[slice(*span)] if span else text
    if span:
        for a,b in [(0,span[0]),(span[1],len(text))]:
            if text[a:b].strip():result['diagnostics'].append(diag('output_contract_failure','Text outside the JSON document',(a,b)))
    try:
        DECODER.decode(payload)
        value,nodes,keys,occurrences=source_map(payload)
        result['scores']['json_validity']=True
        result['duplicate_key_occurrences']=occurrences
    except RecursionError as error:
        result.update(outcome='infrastructure_failure',message='Parser resource limit: '+str(error));return result
    except ValueError as error:
        pos=getattr(error,'pos',None)
        if pos is None:pos=annotate(payload)['first_invalid_position'] or 0
        if isinstance(error,json.JSONDecodeError) and error.msg.startswith('Unterminated string'):
            related=[location(text,base+pos,base+pos+1)];pos=len(payload)
        else:related=[]
        result['diagnostics'].append(diag('syntactic_failure',str(error),(base+pos,min(base+pos+1,base+len(payload))),related=related))
        result['scores'].update(json_validity=False,schema_compliance=False)
        result.update(outcome='output_contract_failure' if span else 'syntactic_failure',message=str(error))
        return result
    try:
        validator=validator_for(schema)(schema)
        errors=list(validator.iter_errors(value))
        _,schema_nodes,_,_=source_map(schema_text)
        def schema_error(error):
            path=tuple(error.absolute_path);rule=tuple(error.absolute_schema_path)
            a,b=nodes.get(path,nodes[()]);related=[];keyword=error.validator
            if keyword=='required':
                related=[location(text,base+a,base+b)]
                a=b-1;b=a
            elif keyword in ('minItems','maxItems'):
                related=[location(text,base+b-1,base+b-1)]
            elif keyword=='additionalProperties' and isinstance(error.instance,dict):
                props=error.schema.get('properties',{});patterns=error.schema.get('patternProperties',{})
                extra=[k for k in error.instance if k not in props and not any(re.search(p,k) for p in patterns)]
                if len(extra)==1:a,b=keys[path+(extra[0],)]
                elif extra:related=[location(text,base+keys[path+(k,)][0],base+keys[path+(k,)][1]) for k in extra]
            elif keyword=='uniqueItems':
                pairs=[(j,i) for i,x in enumerate(error.instance) for j in range(i) if equal(x,error.instance[j])]
                if pairs:
                    first,later=pairs[0];a,b=nodes[path+(later,)];x,y=nodes[path+(first,)];related=[location(text,base+x,base+y)]
            sa,sb=schema_nodes.get(rule,(0,len(schema_text)))
            message=error.message
            if keyword in ('minItems','maxItems'):
                message=f'Expected {"at least" if keyword=="minItems" else "at most"} {error.validator_value} array items; found {len(error.instance)}.'
            elif keyword=='uniqueItems':message='Array items must be unique; equal items are linked below.'
            elif keyword in ('minLength','maxLength'):
                message=f'String has {len(error.instance)} characters; {keyword} is {error.validator_value}.'
            elif len(message)>280:message=message[:277]+'…'
            return diag('wrong_result',message,(base+a,base+b),keyword=keyword,validator_message=error.message,
                        instance_pointer=pointer(path),schema_pointer=pointer(rule),
                        schema_source=location(schema_text,sa,sb),related=related,
                        children=[schema_error(child) for child in error.context])
        result['diagnostics'] += [schema_error(e) for e in errors]
        result['scores']['schema_compliance']=not errors
    except Exception as error:
        result.update(outcome='infrastructure_failure',message='Validator failure: '+str(error));return result
    outcome='output_contract_failure' if span else 'wrong_result' if errors else 'pass'
    result.update(outcome=outcome,message=result['diagnostics'][0]['message'] if result['diagnostics'] else 'Complete JSON satisfies the supplied schema')
    return result


def attach_emission_steps(result,text,prefixes):
    """Map final characters to the step they acquired their final decoded form."""
    birth=[];previous=''
    for step,prefix in prefixes:
        common=0
        for a,b in zip(previous,prefix):
            if a!=b:break
            common+=1
        birth=birth[:common]+[step]*(len(prefix)-common);previous=prefix
    if previous!=text:return
    def visit(d):
        a,b=d['source']['char_start'],d['source']['char_end']
        steps=sorted(set(birth[a:b])) if b>a else ([birth[a-1]] if a else [0])
        d['emission_steps']=steps;d['generated_token_indices']=[s-1 for s in steps if s>0]
        for child in d.get('children',[]):visit(child)
    for d in result['diagnostics']:visit(d)


def diagnose(text,finish,schema):
    def expired(*args):raise TimeoutError('Diagnostic validation exceeded five seconds')
    old=signal.signal(signal.SIGALRM,expired);signal.alarm(5)
    try:return _diagnose(text,finish,schema)
    except TimeoutError as error:
        return {'revision':REVISION,'outcome':'infrastructure_failure','message':str(error),'scores':{},'diagnostics':[],'schema_text':json.dumps(schema,indent=2)}
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,old)
