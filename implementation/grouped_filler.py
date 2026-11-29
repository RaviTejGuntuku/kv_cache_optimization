"""Experimental grouped record proposals, followed by exact validation/native replay.

The group mask enforces object syntax only. This is not the production exact
composite-hole kernel, and never retries or repairs a rejected proposal.
"""
from copy import deepcopy
from decimal import Decimal
from implementation.run_semantic_tasks import exact_json,parse_final
from implementation.schema_validation import validator_for

MISSING=object()
SCALARS={'string','number','integer','boolean','null'}


class ProjectionError(ValueError):
    code='MODEL_OUTPUT_INVALID'


def flat_record(schema):
    if not isinstance(schema,dict) or schema.get('type')!='object':return False
    allowed={'type','properties','required','additionalProperties','title','description','$comment','default','examples','readOnly','writeOnly','deprecated'}
    if set(schema)-allowed or not isinstance(schema.get('additionalProperties',True),bool):return False
    properties=schema.get('properties',{})
    if not properties or not set(schema.get('required',[]))<=set(properties):return False
    for child in properties.values():
        if not isinstance(child,dict):return False
        typ=child.get('type')
        if isinstance(typ,str):types={typ}
        elif isinstance(typ,list):types=set(typ)
        else:return False
        if not types or not types<=SCALARS:return False
        if any(k in child for k in ['if','then','else','allOf','anyOf','oneOf','not','$ref','dependentSchemas']):return False
    return True


def record_scope(packet):
    schema=packet['schema_constraints']['document'];prefix=[]
    for encoded in packet['target'].split('/')[1:]:
        key=encoded.replace('~1','/').replace('~0','~');prefix.append(encoded)
        if not isinstance(schema,dict):return None
        if schema.get('type')=='array':
            if not key.isdigit():return None
            schema=schema.get('items',True)
            if flat_record(schema):return '/'+ '/'.join(prefix),schema
        else:schema=schema.get('properties',{}).get(key,True)
    return None


def scalar_wire(value):
    if type(value) is int:value=Decimal(value)
    if not isinstance(value,Decimal):return exact_json(value)
    if not value.is_finite():raise ValueError('Nonfinite grouped number')
    sign,digits,exponent=value.as_tuple()
    coefficient=''.join(map(str,digits)).lstrip('0')
    if not coefficient:return '0'
    while coefficient.endswith('0'):
        coefficient=coefficient[:-1];exponent+=1
    prefix='-' if sign else ''
    scientific=prefix+coefficient+('e'+str(exponent) if exponent else '')
    point=len(coefficient)+exponent
    fixed_length=(point if exponent>=0 else len(coefficient)+1 if point>0 else 2-point+len(coefficient))+len(prefix)
    if fixed_length>len(scientific):return scientific
    if exponent>=0:fixed=coefficient+'0'*exponent
    elif point>0:fixed=coefficient[:point]+'.'+coefficient[point:]
    else:fixed='0.'+'0'*(-point)+coefficient
    return prefix+fixed


def project(value,decision,scope):
    for encoded in decision['path'][len(scope):].split('/')[1:]:
        key=encoded.replace('~1','/').replace('~0','~')
        value=value.get(key,MISSING) if isinstance(value,dict) else MISSING
    if decision['kind']=='PRESENCE':return str(decision['options'].index('omit' if value is MISSING else 'include'))
    if value is MISSING:raise ValueError('Grouped proposal omitted a required value')
    if decision.get('role') in {'additional_field_presence','additional_field_key'}:
        keys=[key for key in value if key not in decision['blocked_keys']]
        return str(int(bool(keys))) if decision['role']=='additional_field_presence' else scalar_wire(keys[0])
    if decision['kind']=='CHOICE':
        for index,option in enumerate(decision['options']):
            if decision.get('role')=='conditional_choice' and isinstance(option,dict) and 'serialized_json' in option:
                option=parse_final(option['serialized_json'])
            if decision.get('role')=='literal_choice':predicate={'const':parse_final(option['serialized_json'])}
            elif isinstance(option,dict) and 'schema_json' in option:
                predicate=parse_final(option['schema_json'])
            elif isinstance(option,dict) and 'type' in option:predicate=option
            else:predicate={'const':option}
            if validator_for(predicate).is_valid(value):return str(index)
        raise ValueError('Grouped proposal has no feasible choice')
    if decision.get('role')=='additional_properties':
        value={key:item for key,item in value.items() if key not in decision['excluded_keys']}
    return scalar_wire(value)


class GroupedRecords:
    def __init__(self,provider):self.provider=provider;self.records={}

    def finish(self,execution):
        if execution['result']['status']!='success':return execution
        for path,proposal in self.records.items():
            actual=execution['result']['value']
            try:
                for part in path.split('/')[1:]:
                    key=part.replace('~1','/').replace('~0','~')
                    actual=actual[int(key)] if isinstance(actual,list) else actual[key]
                same=validator_for({'const':proposal}).is_valid(actual)
            except (KeyError,IndexError,TypeError):same=False
            if not same:
                return dict(execution,result=dict(status='error',code='MODEL_OUTPUT_INVALID',
                    message='Grouped proposal changed during native replay',path=path),schema_valid=None)
        return execution

    def __call__(self,packet,decision):
        for path,proposal in self.records.items():
            committed=packet['committed'].get(path)
            if isinstance(committed,dict) and 'serialized_json' in committed:
                if not validator_for({'const':proposal}).is_valid(parse_final(committed['serialized_json'])):
                    raise ProjectionError('Grouped proposal changed during native replay')
        scope=record_scope(packet)
        if scope is None:return self.provider(packet,decision)
        path,schema=scope
        response=None
        if path not in self.records:
            question=deepcopy(packet)
            question.update(target=path,breakpoint='VALUE',response_codec='json_value')
            question.pop('options',None)
            question['schema_constraints']['local']=schema
            question['domain_restrictions']=[dict(instruction='Return one complete record for this source entity. Keep facts from the same entity together; do not combine values from other source records.')]
            group_decision=dict(kind='VALUE',path=path,role='additional_properties',response_codec='json_object_text',
                                schema_constraints={'type':'object'},excluded_keys=[],max_value_bytes=packet['generation_limits']['document_bytes'])
            response=self.provider(question,group_decision)
            wire=response['wire']
            if wire.startswith('!FAIL ') or '\n!FAIL ' in wire:return response
            try:
                value=parse_final(wire)
                if not isinstance(value,dict) or not validator_for(schema).is_valid(value):
                    raise ValueError('Grouped proposal violates its record schema')
                self.records[path]=value
            except (ValueError,TypeError,ArithmeticError) as exc:
                from implementation.live_comparison import GenerationFailure
                error=GenerationFailure('MODEL_OUTPUT_INVALID',response.get('metadata',{}),wire)
                error.prompt=response.get('prompt','');raise error from exc
        wire=project(self.records[path],decision,path)
        if response is None:
            return dict(wire=wire,prompt='Deterministic projection from the accepted grouped record proposal.',
                        metadata=dict(output_tokens=0,group_reuse=True,group_path=path))
        return dict(wire=wire,prompt=response.get('prompt',''),metadata=dict(response.get('metadata',{}),
                    group_path=path,group_wire=response['wire'],group_mask_scope='object syntax only; schema checked before native replay'))
