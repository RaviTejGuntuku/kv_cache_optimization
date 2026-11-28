"""Steer the real generator toward a supplied probe. Never used for model prompts.

This tests value reachability, not model quality. Branch membership may use the independent validator to steer a fixture; this
is never part of learned generation or native constraint enforcement. An unreachable candidate or rejected answer is reported, never repaired.
"""
from decimal import Decimal
from implementation.run_semantic_tasks import exact_json,parse_final
from implementation.live_pilot import execute

MISSING=object()

def lookup(value,path):
    for key in path.split('/')[1:]:
        key=key.replace('~1','/').replace('~0','~')
        if isinstance(value,list):
            if not key.isdigit() or int(key)>=len(value):return MISSING
            value=value[int(key)]
        elif isinstance(value,dict):value=value.get(key,MISSING)
        else:return MISSING
    return value


def equal(a,b):
    if isinstance(a,bool) or isinstance(b,bool):return type(a)==type(b) and a==b
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def has_type(value,kind):
    return {'null':value is None,'boolean':type(value) is bool,'string':isinstance(value,str),
            'array':isinstance(value,list),'object':isinstance(value,dict),
            'integer':type(value) in (int,Decimal) and value==int(value) if isinstance(value,(int,Decimal)) else False,
            'number':not isinstance(value,bool) and isinstance(value,(int,float,Decimal))}.get(kind,False)


def steer(candidate,decision):
    target=lookup(candidate,decision['path']);kind=decision['kind']
    if decision.get('role')=='additional_key_domain':
        from implementation.schema_validation import _ecma_pattern_matches, validator_for
        if not isinstance(target,dict):raise ValueError('CANDIDATE_NOT_OBJECT')
        key=next(key for key in target if key not in decision['blocked_keys'])
        # This only steers fixtures; native DFA masks enforce the actual keys.
        return next(i for i,option in enumerate(decision['options'])
                    if (validator_for(parse_final(option['schema_json'])).is_valid(key)
                        if 'schema_json' in option else _ecma_pattern_matches(option['pattern'],key)))
    if decision.get('role') in {'additional_field_presence','additional_field_key'}:
        if not isinstance(target,dict):raise ValueError('CANDIDATE_NOT_OBJECT')
        keys=[key for key in target if key not in decision['blocked_keys']]
        return int(bool(keys)) if decision['role']=='additional_field_presence' else keys[0]
    if kind=='PRESENCE':return decision['options'].index('omit' if target is MISSING else 'include')
    if kind=='COUNT':
        if not isinstance(target,list):raise ValueError('CANDIDATE_NOT_ARRAY')
        return len(target)
    if kind=='CHOICE':
        if decision.get('role')=='literal_choice':
            return next(i for i,option in enumerate(decision['options']) if equal(parse_final(option['serialized_json']),target))
        def matches(value):
            if 'matching_field' in decision:
                value=value.get(decision['matching_field'],MISSING) if isinstance(value,dict) else MISSING
            if 'matching_schema' in decision:
                from implementation.schema_validation import validator_for
                return value is not MISSING and validator_for(decision['matching_schema']).is_valid(value)
            return any(equal(value,m) for m in decision['matching_values'])
        if decision.get('role')=='contains_partition':
            matched=matches(target)
            return decision['options'].index({'matches_contains':matched})
        if decision.get('role')=='contains_count':
            if not isinstance(target,list):raise ValueError('CANDIDATE_NOT_ARRAY')
            count=sum(matches(v) for v in target)
            return decision['options'].index({'matching_items':count})
        for i,option in enumerate(decision['options']):
            if decision.get('role')=='conditional_choice' and isinstance(option,dict) and 'serialized_json' in option:
                option=parse_final(option['serialized_json'])
            if isinstance(option,dict) and 'present' in option:
                if (target is MISSING and option=={'present':False}) or (target is not MISSING and option.get('present') and equal(option.get('value'),target)):return i
            elif isinstance(option,dict) and 'schema_json' in option:
                from implementation.schema_validation import validator_for
                if target is not MISSING and validator_for(parse_final(option['schema_json'])).is_valid(target):return i
            elif isinstance(option,dict) and set(option)=={'type'}:
                if target is not MISSING and has_type(target,option['type']):return i
            elif target is not MISSING and equal(option,target):return i
        raise ValueError('CANDIDATE_OUTSIDE_AVAILABLE_OPTIONS')
    if target is MISSING:raise ValueError('CANDIDATE_MISSING_REQUIRED_VALUE')
    if decision.get('role')=='additional_properties':
        if not isinstance(target,dict):raise ValueError('CANDIDATE_NOT_OBJECT')
        return {k:v for k,v in target.items() if k not in decision['excluded_keys']}
    return target


def canonical_wire(value):
    """Fixture serialization, never a repair of learned output."""
    from implementation.grouped_filler import scalar_wire
    if isinstance(value,dict):
        return '{'+','.join(exact_json(key)+':'+canonical_wire(value[key]) for key in sorted(value))+'}'
    if isinstance(value,list):return '['+','.join(map(canonical_wire,value))+']'
    return scalar_wire(value)


def numeric_probe_wire(value,decision):
    """Choose a fixture spelling, not a retry or repair of learned output."""
    wire=canonical_wire(value)
    dfa=decision.get('byte_dfa')
    if dfa is not None and isinstance(value,(int,Decimal)) and value==int(value):
        state=0
        for byte in wire.encode():
            state=dfa['transitions'][state][byte]
            if state<0:break
        if state<0 or not dfa['accepting'][state]:
            # Draft-04 integer plans exclude otherwise equivalent exponents.
            wire=str(int(value))
    return wire


def probe(case,candidate):
    candidate=parse_final(exact_json(candidate))
    def provider(packet,decision):
        value=steer(candidate,decision)
        if decision.get('response_codec')=='json_number_text':
            wire=numeric_probe_wire(value,decision)
        else:wire=canonical_wire(value) if 'excluded_wires' in decision else exact_json(value)
        return {'wire':wire}
    report=execute(case,provider)
    result=report['result']
    return dict(accepted_value=result['status']=='success' and equal(result['value'],candidate),
                status=result['status'],code=result.get('code'),holes=len(report['trace']))
