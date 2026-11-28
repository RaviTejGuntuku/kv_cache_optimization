"""Manually authored SLA record/dictionary dispatch; no schema interpreter."""
import json
import re
import lmql
from .manual_lmql_primitives import JSON_PATTERNS, json_value, json_object, canonical_key

P27 = dict(JSON_PATTERNS, MAP_KEY=r'^[a-zA-Z0-9]*$', BOOLEAN=r'(true|false)')
NUMBER_HEAD = r'[-0-9]'
CONFIG_VALUE_HEAD = r'[tf"0-9-]'

@lmql.query
async def records27(KIND, SEEN=(), PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        P = P27
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        stack = [('tail', ('root',[canonical_key(key) for key in SEEN]))] if KIND == 'root_tail' else [(KIND,None)]
        while stack:
            kind,data = stack.pop()
            if kind == 'literal':
                "{data}"
            elif kind == 'string':
                "[TEXT]" where REGEX(TEXT,P['STRING'])
            elif kind == 'boolean':
                "[BOOLEAN]" where REGEX(BOOLEAN,P['BOOLEAN'])
            elif kind == 'number':
                NUMBER = json_value(NUMBER_HEAD, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                '{NUMBER}'
            elif kind == 'any':
                ANY = json_value(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                '{ANY}'
            elif kind == 'object':
                OBJECT = json_object(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                '{OBJECT}'
            elif kind == 'config_value':
                VALUE = json_value(CONFIG_VALUE_HEAD, PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                '{VALUE}'
            elif kind == 'array':
                "[["
                "[FIRST]" where REGEX(FIRST,P['ARRAY_FIRST'])
                if FIRST != ']':
                    stack.extend([('array_tail',data),(data,None)])
            elif kind == 'array_tail':
                "[END]" where REGEX(END,P['ARRAY_NEXT'])
                if END == ',':
                    stack.extend([('array_tail',data),(data,None)])
            elif kind == 'tail':
                "[END]" where REGEX(END,P['OBJECT_NEXT'])
                if END == ',':
                    stack.append(('key',data))
            elif kind == 'key':
                record,seen = data
                "[KEY]" where REGEX(KEY,P['STRING']) and not KEY in seen
                decoded = json.loads(KEY)
                ":"
                stack.append(('tail',(record,seen+[KEY])))
                child = 'any'
                if record == 'root' and decoded in ['configuration','scopedConfiguration','validity','infrastructure','definitions','_schema','scopes','scope','log','pricing','billing','metrics','rate','quota','scopedQuota','scopedRate','limit','guarantee','guarantee_scope','scoped_guarante','with','window','evidence','compensation','compensation_of','over']:
                    child = decoded
                elif record == 'context':
                    if decoded in ['provider','consumer','iAgree']:
                        child = 'string'
                    elif decoded in ['validity','infrastructure']:
                        child = decoded
                elif record == 'terms':
                    if decoded == 'configurations':
                        child = 'configurations'
                    elif decoded in ['quotas','rates']:
                        child = ('array','quota' if decoded=='quotas' else 'rate')
                elif record == 'validity' and decoded == 'end':
                    child = 'string'
                elif record == 'definitions' and decoded == 'logs':
                    child = 'log'
                elif record in ['schema_record','over_record'] and decoded in ['description','type','unit']:
                    child = 'string'
                elif record == 'scope_record':
                    if decoded == 'metadata':
                        child = 'object'
                    elif decoded == 'format':
                        child = 'string'
                elif record == 'log_record':
                    if decoded == 'default':
                        child = 'boolean'
                    elif decoded == 'scopes':
                        child = 'log_scopes'
                elif record == 'pricing':
                    if decoded == 'cost':
                        child = 'number'
                    elif decoded == 'currency':
                        child = 'string'
                elif record == 'billing':
                    if decoded in ['period','initial']:
                        child = 'string'
                    elif decoded in ['penalties','rewards']:
                        child = ('array','compensation')
                elif record == 'metric_record':
                    if decoded == 'schema':
                        child = 'schema_record'
                    elif decoded == 'computer':
                        child = 'string'
                    elif decoded in ['parameters','scope','metadata']:
                        child = 'object'
                    elif decoded == 'defaultStateReload':
                        child = 'boolean'
                    elif decoded == 'window':
                        child = 'window'
                elif record == 'limit' and decoded == 'period':
                    child = 'string'
                elif record == 'scoped_guarante' and decoded in ['evidences','penalties','rewards']:
                    child = ('array','evidence' if decoded=='evidences' else 'compensation')
                elif record == 'window' and decoded == 'end':
                    child = 'string'
                elif record == 'evidence_record':
                    if decoded == 'schema':
                        child = 'object'
                    elif decoded == 'computer':
                        child = 'string'
                elif record == 'compensation':
                    if decoded == 'of':
                        child = ('array','compensation_of')
                    elif decoded == 'aggegatedBy':
                        child = 'string'
                    elif decoded == 'groupBy':
                        child = 'nested_objects'
                    elif decoded == 'upTo':
                        child = 'number'
                elif record == 'compensation_of' and decoded == 'condition':
                    child = 'string'
                elif record == 'configurations':
                    child = 'configuration'
                elif re.search(P['MAP_KEY'],decoded):
                    if record == 'infrastructure' or record == 'stringmap':
                        child = 'string'
                    elif record == '_schema' or record == 'over':
                        child = 'schema_record'
                    elif record == 'scopes':
                        child = 'scope_inner'
                    elif record == 'scope_inner':
                        child = 'scope_record'
                    elif record == 'log':
                        child = 'log_record'
                    elif record == 'log_scopes':
                        child = 'stringmap'
                    elif record == 'metrics':
                        child = 'metric_record'
                    elif record in ['with','nested_objects']:
                        child = 'object'
                    elif record == 'evidence':
                        child = 'evidence_record'
                stack.append(child if isinstance(child,tuple) else (child,None))
            elif kind in ['scope','guarantee_scope']:
                OBJECT = json_object(PREFIX=context.prompt, model=context.interpreter.model, output_writer=context.interpreter.output_writer, max_len=context.interpreter.extra_kwargs["max_len"])
                '{OBJECT}'
            elif kind in ['infrastructure','_schema','scopes','scope_inner','log','log_scopes','stringmap','metrics','with','nested_objects','evidence','over','configurations','schema_record','billing','metric_record','evidence_record']:
                "{{"
                "[FIRST]" where REGEX(FIRST,P['OBJECT_FIRST'])
                if FIRST != '}':
                    stack.append(('key',(kind,[])))
            elif kind == 'context':
                '{{"definitions":'
                stack.extend([('tail',(kind,['"definitions"'])),('definitions',None)])
            elif kind == 'definitions':
                '{{"schemas":'
                stack.extend([('tail',(kind,['"schemas"','"scopes"'])),('scopes',None),('literal',',"scopes":'),('_schema',None)])
            elif kind == 'terms':
                '{{"pricing":'
                stack.extend([('tail',(kind,['"pricing"','"metrics"','"guarantees"'])),('array','guarantee'),('literal',',"guarantees":'),('metrics',None),('literal',',"metrics":'),('pricing',None)])
            elif kind == 'configuration':
                '{{"scope":'
                stack.extend([('tail',(kind,['"scope"','"of"'])),('array','scopedConfiguration'),('literal',',"of":'),('object',None)])
            elif kind == 'scopedConfiguration':
                '{{"scope":'
                stack.extend([('tail',(kind,['"scope"','"value"'])),('config_value',None),('literal',',"value":'),('object',None)])
            elif kind == 'validity':
                '{{"initial":[INITIAL],"timeZone":[ZONE]' where REGEX(INITIAL,P['STRING']) and REGEX(ZONE,P['STRING'])
                stack.append(('tail',(kind,['"initial"','"timeZone"'])))
            elif kind == 'scope_record':
                '{{"name":[NAME],"description":[DESCRIPTION],"type":[TYPE]' where REGEX(NAME,P['STRING']) and REGEX(DESCRIPTION,P['STRING']) and REGEX(TYPE,P['STRING'])
                stack.append(('tail',(kind,['"name"','"description"','"type"'])))
            elif kind == 'log_record':
                '{{"uri":[URI],"stateUri":[STATE],"measures":[MEASURES]' where REGEX(URI,P['STRING']) and REGEX(STATE,P['STRING']) and REGEX(MEASURES,P['STRING'])
                stack.append(('tail',(kind,['"uri"','"stateUri"','"measures"'])))
            elif kind == 'pricing':
                '{{"billing":'
                stack.extend([('tail',(kind,['"billing"'])),('billing',None)])
            elif kind in ['rate','quota']:
                '{{"id":[ID],"scope":' where REGEX(ID,P['STRING'])
                stack.extend([('tail',(kind,['"id"','"scope"','"over"','"of"'])),('array','scopedRate' if kind=='rate' else 'scopedQuota'),('literal',',"of":'),('nested_objects',None),('literal',',"over":'),('nested_objects',None)])
            elif kind in ['scopedQuota','scopedRate']:
                '{{"scope":'
                stack.extend([('tail',(kind,['"scope"','"limits"'])),('array','limit'),('literal',',"limits":'),('object',None)])
            elif kind == 'limit':
                '{{"max":'
                stack.extend([('tail',(kind,['"max"'])),('number',None)])
            elif kind == 'guarantee':
                '{{"id":[ID],"scope":' where REGEX(ID,P['STRING'])
                stack.extend([('tail',(kind,['"id"','"scope"','"of"'])),('array','scoped_guarante'),('literal',',"of":'),('object',None)])
            elif kind == 'scoped_guarante':
                '{{"scope":'
                stack.extend([('tail',(kind,['"scope"','"objective"','"with"','"window"'])),('window',None),('literal',',"window":'),('with',None),('literal',',"with":'),('string',None),('literal',',"objective":'),('object',None)])
            elif kind == 'window':
                '{{"type":[TYPE],"period":[PERIOD],"initial":[INITIAL]' where REGEX(TYPE,P['STRING']) and REGEX(PERIOD,P['STRING']) and REGEX(INITIAL,P['STRING'])
                stack.append(('tail',(kind,['"type"','"period"','"initial"'])))
            elif kind == 'compensation':
                '{{"over":'
                stack.extend([('tail',(kind,['"over"'])),('over',None)])
            elif kind == 'compensation_of':
                '{{"value":[VALUE]' where REGEX(VALUE,P['STRING'])
                stack.append(('tail',(kind,['"value"'])))
        return context.prompt[start:]
    """
