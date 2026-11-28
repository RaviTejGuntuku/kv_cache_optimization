"""Compact question-answer rendering; source and choices come only from packets."""
import json
from benchmarking.grammar_headroom.hole_prompt_templates import STEMS,CODECS
from implementation.run_semantic_tasks import exact_json,parse_final



SOURCE_POLICY = (
    'Preserve supplied facts and source order. Follow explicit instructions to create or choose '
    'new values, even when other fields are extracted from source facts. A request to generate '
    'an identifier, choose reasonable values, or construct an example authorizes that choice; '
    'the chosen value need not already appear in the source. This permission applies only to '
    'the requested choices. It does not authorize inventing missing observed measurements. '
    'If a required extraction fact is absent, report !FAIL EVIDENCE_MISSING.')


EXTRA_FIELDS_QUESTION = ('Which explicitly requested fields are MISSING from this object? '
    'Return an object containing ONLY those missing fields. If there are none, return {}. '
    'This is NOT a request to regenerate the object. Never repeat an excluded key.')


def extra_fields_hole(packet):
    return any('excluded_keys' in restriction for restriction in packet.get('domain_restrictions', []))


def matching_question(packet):
    if packet['breakpoint']!='CHOICE':return None
    rule=next((r for r in packet.get('domain_restrictions',[]) if 'matching_values' in r or 'matching_schema' in r),None)
    if rule is None:return None
    condition=('satisfying this schema: '+exact_json(rule['matching_schema'])
               if 'matching_schema' in rule else 'in '+exact_json(rule['matching_values']))
    field=('their field '+exact_json(rule['matching_field']) if 'matching_field' in rule else 'their values')
    if 'total_items' in rule:
        return ('How many final array items should have '+field+' '+condition+
                '? Choose the option with that matching_items count. Return its option index, not the count itself.')
    subject=("this array item's field "+exact_json(rule['matching_field']) if 'matching_field' in rule else "this array item's value")
    action=('satisfy this schema: '+exact_json(rule['matching_schema'])
            if 'matching_schema' in rule else 'be in '+exact_json(rule['matching_values']))
    return ('Should '+subject+' '+action+
            '? Choose the corresponding matches_contains option. Return its option index.')


def numeric_limits(packet):
    profile=packet.get('generation_limits',{}).get('numeric_profile')
    if profile is None:return ''
    return (f"Numeric-hole limits: at most {profile['significant_digits']} significant decimal digits; "
            f"nonzero magnitude must be at least 1e{profile['min_order']} and below 1e{profile['max_order']+1}. "
            "Zero is allowed only when the schema permits it. If an exact required fact cannot fit these limits, report !FAIL ANSWER_OUTSIDE_LIMITS.")

def target_description(packet):
    schema=packet['schema_constraints']['document'];parts=[]
    for encoded in packet['target'].split('/')[1:]:
        key=encoded.replace('~1','/').replace('~0','~')
        if isinstance(schema,dict) and schema.get('type')=='array':
            ordinal={0:'first',1:'second',2:'third'}.get(int(key),str(int(key)+1)+'th')
            parts.append(f'{ordinal} array item in source order');schema=schema.get('items',{})
        else:
            parts.append('field '+json.dumps(key,ensure_ascii=False));schema=schema.get('properties',{}).get(key,{}) if isinstance(schema,dict) else {}
    return ' → '.join(parts) if parts else 'the root document'


def render_compact(packet):
    kind=packet['breakpoint'];target=target_description(packet)
    committed={}
    for k,v in packet['committed'].items():
        if isinstance(v,dict) and set(v)=={'serialized_json'}:
            committed[k]=parse_final(v['serialized_json'])
        else:committed[k]=v
    lines=['You fill ONE hole in a JSON document. The engine writes the surrounding structure.',
        'Follow the original request. For extraction, copy all supplied facts, including optional fields, and preserve source order. Do not invent missing facts.',
        'If the request only asks for a schema-conforming example, arbitrary valid example values are allowed.',
        '\nORIGINAL REQUEST / CONTEXT\n'+packet['task']]
    if packet.get('source'):lines.append(packet['source'])
    lines+=['\nDOCUMENT SCHEMA (context, not the requested output):\n'+exact_json(packet['schema_constraints']['document']),
            '\nALREADY DECIDED:\n'+exact_json(committed),
            '\nCURRENT HOLE: '+target+'\nJSON Pointer: '+json.dumps(packet['target']),
            'Local constraints: '+exact_json(packet['schema_constraints']['local'])]
    if numeric_limits(packet):lines.append(numeric_limits(packet))
    if packet.get('description'):lines.append('Description: '+packet['description'])
    if packet.get('domain_restrictions'):lines.append('Restrictions: '+exact_json(packet['domain_restrictions']))
    if 'options' in packet:
        lines.append('Options (return an INDEX):')
        lines.extend(str(i)+': '+exact_json(o['value']) for i,o in enumerate(packet['options']))
    lines.extend(['\nQUESTION: '+(EXTRA_FIELDS_QUESTION if extra_fields_hole(packet) else matching_question(packet) or STEMS[kind].format(target=target)),
                  'OUTPUT: '+CODECS[packet['response_codec']],
                  'Return ONLY the answer to this hole. Do not wrap it in an object or return the full document. No Markdown or explanation.',
                  'A string answer must be a JSON string, including quotation marks.',
                  'If evidence needed for extraction is missing, return a raw newline followed by !FAIL EVIDENCE_MISSING.',
                  SOURCE_POLICY,
                  'FINAL ANSWER:'])
    return '\n'.join(lines)


def render_concise(packet):
    """Minimal local question, with original source retained verbatim."""
    kind=packet['breakpoint'];path=packet['target'];target=target_description(packet)
    parent=path if extra_fields_hole(packet) else (path.rsplit('/',1)[0] if '/' in path else '')
    current={k[len(parent)+1:]:parse_final(v['serialized_json']) for k,v in packet['committed'].items()
             if k.startswith(parent+'/') and '/' not in k[len(parent)+1:] and isinstance(v,dict) and 'serialized_json' in v}
    lines=['Answer ONE question about the original request below. The JSON engine supplies all surrounding structure.',
           '<original_request>\n'+packet['task']+'\n'+packet.get('source','')+'\n</original_request>',
           'Current target: '+target,
           'Other fields already chosen in this SAME record: '+exact_json(current)]
    if numeric_limits(packet):lines.append(numeric_limits(packet))
    if packet.get('description'):lines.append('Field description: '+packet['description'])
    if extra_fields_hole(packet):lines.append('QUESTION: '+EXTRA_FIELDS_QUESTION)
    elif matching_question(packet):lines.append('QUESTION: '+matching_question(packet))
    elif kind=='VALUE':
        lines+=['Required value constraints: '+exact_json(packet['schema_constraints']['local']),
                'QUESTION: What is the value of '+target+'?']
    elif kind=='COUNT':lines.append('QUESTION: How many items does the original request require?')
    elif kind=='PRESENCE':lines.append('QUESTION: Is a value provided or explicitly requested for '+target+'? If unspecified, choose omit.')
    else:lines.append('QUESTION: Which option for '+target+' agrees with the original request?')
    if 'options' in packet:lines.extend(str(i)+': '+exact_json(o['value']) for i,o in enumerate(packet['options']))
    if packet.get('domain_restrictions'):lines.append('Restrictions: '+exact_json(packet['domain_restrictions']))
    lines+=['Output '+CODECS[packet['response_codec']],
            'Only answer this question. Do not output a field name, record, array, or full document unless that is the value requested.',
            'Preserve source order. Copy exact facts. For witness-only requests, any valid example is allowed.',
            'If a required extraction fact is absent: output a newline followed by !FAIL EVIDENCE_MISSING.',
            SOURCE_POLICY,
            'Answer:']
    return '\n'.join(lines)


def partial_document(packet,mark_hole=True):
    root=[] if (isinstance(packet['schema_constraints']['document'],dict) and packet['schema_constraints']['document'].get('type')=='array') or '/@count' in packet['committed'] else {}
    def put(path,value):
        nonlocal root
        if path=='':root=value;return
        parts=[s.replace('~1','/').replace('~0','~') for s in path.split('/')[1:]]
        node=root
        for i,key in enumerate(parts):
            last=i==len(parts)-1
            prefix='/'+'/'.join(path.split('/')[1:i+2])
            next_value=value if last else ([] if prefix+'/@count' in packet['committed'] else {})
            if isinstance(node,list):
                index=int(key)
                while len(node)<=index:node.append({})
                if last:node[index]=next_value
                node=node[index]
            else:
                if last or key not in node:node[key]=next_value
                node=node[key]
    for path,value in packet['committed'].items():
        if isinstance(value,dict) and 'serialized_json' in value:put(path,parse_final(value['serialized_json']))
    if mark_hole:put(packet['target'],'<CURRENT_HOLE>')
    return root


def render_prefix(packet):
    kind=packet['breakpoint']
    extras=any('excluded_keys' in r for r in packet.get('domain_restrictions',[]))
    lines=['You complete one hole in a partially generated JSON document.',
           'For extraction, preserve the order in which entities appear in the source. The nth array item corresponds to the nth source entity. Never sort or reorder entities by their values.',
           'Original request and source:\n'+packet['task']+'\n'+packet.get('source',''),
           'Full schema (context only): '+exact_json(packet['schema_constraints']['document']),
           'Partially generated document (later fields/items have not been generated yet):\n'+exact_json(partial_document(packet,mark_hole=not extras)),
           'Current hole: '+target_description(packet),
           'Local constraints: '+exact_json(packet['schema_constraints']['local'])]
    if numeric_limits(packet):lines.append(numeric_limits(packet))
    if extras:lines.append('QUESTION: '+EXTRA_FIELDS_QUESTION)
    elif kind=='PRESENCE':lines.append('Decide whether to include this field. Include it when the original request explicitly asks for it or supplies its value, even though the schema makes it optional. Omit it only when neither the request nor the source calls for it.')
    elif kind=='COUNT':lines.append('Choose how many source items the array must contain. Return the count, not the list.')
    elif kind=='CHOICE':
        lines.append('QUESTION: '+(matching_question(packet) or 'Select the option that matches the source.'))
    else:lines.append('Replace <CURRENT_HOLE> with the correct value from the source.')
    if 'options' in packet:lines.extend(str(i)+': '+exact_json(o['value']) for i,o in enumerate(packet['options']))
    if packet.get('domain_restrictions'):lines.append('Restrictions: '+exact_json(packet['domain_restrictions']))
    lines.extend(['Return '+CODECS[packet['response_codec']],
                  'Output only the replacement answer, NEVER the surrounding object/document. Strings must include JSON quotation marks.',
                  'If the original request asks only for a schema-conforming document and supplies no record facts, choose arbitrary valid values; do not report missing evidence. It need not use the word example. If record facts are supplied, never invent missing extraction facts.',
                  'If required evidence is absent, output !FAIL EVIDENCE_MISSING without quotation marks. A statement that a measurement was made does not supply its numeric value.',
                  SOURCE_POLICY,
            'Answer:'])
    return '\n'.join(lines)


def render_evidence_check(packet):
    return '\n'.join([
        'Decide whether ONE requested answer is supported. Do not generate the answer yet.',
        'Original request and source:\n'+packet['task']+'\n'+packet.get('source',''),
        'Target: '+target_description(packet),
        'Question to be answered: '+STEMS[packet['breakpoint']].format(target=target_description(packet)),
        'Local constraints: '+exact_json(packet['schema_constraints']['local']),
        'Already decided: '+exact_json(packet['committed']),
        'Does the source supply or logically determine the specific value needed here? A statement that a measurement was made does not supply its value. Do not guess missing measurements.',
        '0: The answer is supported by the source, or the request explicitly permits inventing an example.',
        '1: A required fact is missing from the source.',
        '2: The source is ambiguous.',
        '3: The source conflicts with the required schema.',
        '4: The answer cannot fit the declared limits.',
        '5: Refuse to answer.',
        'Return only one integer option index.'])


CONFORMANCE_POLICY = (
    'This is a schema-conformance experiment. Prefer values supported by the request and context. '
    'When a required answer is underspecified, choose an allowed value so generation can finish. '
    'Semantic abstention is disabled in this mode. Return only the requested answer, not a failure message.')


def conformance_question(packet):
    target=json.dumps(packet['target'] or '/',ensure_ascii=False)
    role=packet.get('hole_role')
    if role=='additional_field_presence':
        return ('Does the object at '+target+' need another field explicitly requested for THIS object? '
                'Choose finish object when its requested fields are complete or none were requested. '
                'Do not copy fields from a parent or unrelated object.')
    if role=='additional_field_key':
        return ('What is the NAME of the next requested field INSIDE the object at '+target+'? '
                'Return only its name as a JSON string. Do not return a value, colon, or object. '
                'The generator asks for its value next.')
    if role=='json_type':
        return ('Which JSON type does the requested value at '+target+' have? '
                'Choose the type of that value, not the containing document. '
                'For an unspecified value, prefer a simple scalar when an allowed option permits it.')
    if matching_question(packet):return matching_question(packet)
    if packet['breakpoint']=='PRESENCE':
        return 'Is the optional field at '+target+' requested? If not, choose omit.'
    if packet['breakpoint']=='COUNT':
        return 'How many items are requested at '+target+'? If unspecified, prefer the smallest allowed count.'
    if packet['breakpoint']=='VALUE':
        return 'What is the value at '+target+'? Return only that value, not a field name or the surrounding document.'
    return 'Which listed option best satisfies the request for '+target+'? Return only its option index.'


def render_conformance(packet):
    """Separate experimental policy; never relabel it as a grounded prompt run."""
    restrictions=[{key:value for key,value in rule.items() if key!='instruction'}
                  for rule in packet.get('domain_restrictions',[])]
    lines=[CONFORMANCE_POLICY,
           'Original request: '+packet['task'], 'Source/context: '+packet.get('source',''),
           'Document schema: '+exact_json(packet['schema_constraints']['document']),
           'Decision: '+packet['target'], 'Decision kind: '+packet['breakpoint'],
           'Already decided: '+exact_json(packet['committed']),
           'Local constraints: '+exact_json(packet['schema_constraints']['local']),
           'Generation limits: '+exact_json(packet.get('generation_limits',{})),
           'Domain restrictions: '+exact_json(restrictions)]
    if packet.get('description'):lines.append('Description: '+packet['description'])
    lines.append('QUESTION: '+conformance_question(packet))
    if 'options' in packet:lines.extend(str(i)+': '+exact_json(option['value']) for i,option in enumerate(packet['options']))
    lines+=['Answer format: '+CODECS[packet['response_codec']], 'Answer:']
    return '\n'.join(lines)



def _same_json_value(left,right):
    # Python considers True == 1. They are distinct JSON values, and must not
    # cause a conflicting committed fact to disappear from model context.
    if type(left) is not type(right):return False
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(_same_json_value(left[k],right[k]) for k in left)
    if isinstance(left,list):
        return len(left)==len(right) and all(_same_json_value(a,b) for a,b in zip(left,right))
    return left==right


def _deduplicate_committed_values(committed,complete_paths):
    retained={};ancestors=[]
    for path in sorted(committed,key=lambda p:len(p.split('/')) if p else 0):
        value=committed[path];redundant=False
        if path in complete_paths:
            for ancestor in ancestors:
                if not path.startswith(ancestor+'/'):continue
                found=retained[ancestor]
                for part in path[len(ancestor)+1:].split('/'):
                    key=part.replace('~1','/').replace('~0','~')
                    if isinstance(found,dict) and key in found:found=found[key]
                    elif isinstance(found,list) and key.isascii() and key.isdigit() and str(int(key))==key and int(key)<len(found):
                        found=found[int(key)]
                    else:break
                else:
                    if _same_json_value(found,value):redundant=True;break
        if not redundant:
            retained[path]=value
            if path in complete_paths:ancestors.append(path)
    return retained

def render_conformance_local(packet):
    """Experimental local-context ablation, not a semantic-equivalence claim.

    Keep every committed value and decision, but represent repeated descendant
    values once when an identical value is already present in a complete ancestor.
    Omit the full document schema and internal selected-schema copies. Constraints remain enforced by the
    generator; removing global schema context may change semantic choices.
    """
    annotations={}
    def descriptions(value,path):
        if isinstance(value,dict):
            for key,item in value.items():
                child=path+'/'+key.replace('~','~0').replace('/','~1')
                if key in ('title','description') and isinstance(item,str):annotations[child]=item
                else:descriptions(item,child)
        elif isinstance(value,list):
            for i,item in enumerate(value):descriptions(item,path+'/'+str(i))
    descriptions(packet['schema_constraints']['document'],'document')
    committed={};complete_paths=set()
    for path,value in packet['committed'].items():
        if path.endswith('/@schema') and isinstance(value,dict) and set(value)=={'schema_json'}:
            descriptions(parse_final(value['schema_json']),'selected'+path)
        elif isinstance(value,dict) and set(value)=={'serialized_json'}:
            committed[path]=parse_final(value['serialized_json'])
            complete_paths.add(path)
        else:committed[path]=value
    committed=_deduplicate_committed_values(committed,complete_paths)
    restrictions=[{key:value for key,value in rule.items() if key!='instruction'}
                  for rule in packet.get('domain_restrictions',[])]
    lines=[CONFORMANCE_POLICY,
           'Original request: '+packet['task'], 'Source/context: '+packet.get('source',''),
           'Decision: '+packet['target'], 'Decision kind: '+packet['breakpoint'],
           'Already decided: '+exact_json(committed),
           'Local constraints: '+exact_json(packet['schema_constraints']['local']),
           'Generation limits: '+exact_json(packet.get('generation_limits',{})),
           'Domain restrictions: '+exact_json(restrictions)]
    if annotations:lines.append('Schema descriptions: '+exact_json(annotations))
    if packet.get('description'):lines.append('Description: '+packet['description'])
    lines.append('QUESTION: '+conformance_question(packet))
    if 'options' in packet:lines.extend(str(i)+': '+exact_json(option['value']) for i,option in enumerate(packet['options']))
    lines+=['Answer format: '+CODECS[packet['response_codec']], 'Answer:']
    return '\n'.join(lines)
