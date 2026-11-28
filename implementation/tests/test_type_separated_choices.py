"""Type-separated alternatives permit independent nested choices, not products."""
import json
import itertools
import unittest
from jsonschema import Draft202012Validator, Draft4Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class TypeSeparatedChoices(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,candidates):
        compiled=self.compile(schema)
        self.assertEqual(compiled['status'],'compiled',compiled)
        oracle=Draft4Validator(schema) if 'draft-04' in schema.get('$schema','') else Draft202012Validator(schema)
        case=dict(id='type-separated',schema=schema,task='',source='',max_output_bytes=200)
        for value in candidates:
            result=probe(case,value)
            self.assertEqual(result['accepted_value'],oracle.is_valid(value),(value,result))

    def test_original_license_subschema(self):
        manifest=json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())
        original=next(c['schema'] for c in manifest['cases'] if c['case_id']=='D14')
        schema={'$schema':original['$schema'],'definitions':original['definitions'],
                '$ref':'#/definitions/license'}
        self.check(schema,['MIT','',{}, {'type':'MIT'},{'url':'https://example.org/license'},
                           {'type':'MIT','url':'https://example.org/license'},
                           {'type':3},{'url':None},3,[],None])

    def test_both_outer_applicators_and_multiple_independent_fields(self):
        for keyword in ['anyOf','oneOf']:
            schema={keyword:[{'type':'string'},
                {'type':'object','properties':{'a':{'enum':[0,1]},'b':{'enum':['x','y']}},
                 'additionalProperties':False,'anyOf':[{'required':['a']},{'required':['b']}]}]}
            candidates=['text',{},None,[],{'a':2}]
            candidates += [{'a':a,'b':b} for a,b in itertools.product([0,1],['x','y'])]
            candidates += [{'a':0},{'b':'y'}]
            self.check(schema,candidates)

    def test_deeper_separated_decisions_and_empty_branches(self):
        schema={'oneOf':[{'type':'null'},{'type':'object','properties':{'v':{'type':'boolean'}},
            'oneOf':[{'required':['v']},{'required':['missing']}]}]}
        self.check(schema,[None,{}, {'v':True},{'missing':0}, {'v':False,'missing':0}])
        schema={'oneOf':[{'type':'string','minLength':4,'maxLength':2},
            {'type':'object','anyOf':[{'required':['a']},{'required':['b']}]}]}
        self.check(schema,['a',{}, {'a':1},{'b':2},{'a':1,'b':2}])

    def test_overlapping_and_absent_type_guards_still_rejected(self):
        inner={'anyOf':[{'const':1},{'const':2}]}
        for schema in [
            {'oneOf':[{'type':'integer',**inner},{'type':'number'}]},
            {'oneOf':[{'type':'object',**inner},{'type':'object'}]},
            {'oneOf':[inner,{'type':'string'}]},
            {'oneOf':[{'type':'string'}, {'type':'object','allOf':[inner,inner]}]}]:
            self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_COMBINATION',schema)
