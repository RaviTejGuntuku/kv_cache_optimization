"""Finite controller predicates are evaluated AOT, preserving absence truth."""
import itertools
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

class ConditionalPredicates(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,candidates):
        result=self.compile(schema,128)
        self.assertEqual(result['status'],'compiled',result)
        validator=Draft202012Validator(schema)
        for value in candidates:
            result=probe(dict(id='finite-guard',schema=schema,task='',source='',max_output_bytes=128),value)
            self.assertEqual(result['accepted_value'],validator.is_valid(value),(value,result))

    def schema(self,values,predicate,required=False):
        return {'type':'object','properties':{'mode':{'enum':values},'label':{'enum':['yes','no']}},
                'required':['label'],'additionalProperties':False,
                'if':{'type':'object','description':'Controller test',
                      'properties':{'mode':predicate},**({'required':['mode']} if required else {})},
                'then':{'properties':{'label':{'const':'yes'}}},
                'else':{'properties':{'label':{'const':'no'}}}}

    def test_string_and_numeric_predicates(self):
        for values,predicate in [
                (['air','ground','a',None,2],{'type':'string','pattern':'^a','minLength':2}),
                ([-1,0,1,2,3,4],{'minimum':1,'multipleOf':2}),
                (['air','ground'],{'not':{'enum':['air']}}),
                ([True,False],False),([True,False],True)]:
            for required in [False,True]:
                schema=self.schema(values,predicate,required)
                candidates=[{'mode':v,'label':label} for v,label in itertools.product(values,['yes','no'])]
                candidates += [{'label':label} for label in ['yes','no']]
                self.check(schema,candidates)

    def test_presence_only_guard(self):
        schema=self.schema(['a','b'],True)
        schema['if']={'required':['mode']}
        self.check(schema,[{'label':'yes'},{'label':'no'},
                           {'mode':'a','label':'yes'},{'mode':'a','label':'no'}])

    def test_constant_guards_do_not_require_a_controller(self):
        for guard in [True,False]:
            schema={'type':'string','maxLength':2,'if':guard,
                    'then':{'minLength':1},'else':{'maxLength':0}}
            self.check(schema,['','a','ab','abc',None])

    def test_guard_composition_stays_outside_the_local_predicate_fragment(self):
        schema=self.schema(['a','b'],{'anyOf':[{'const':'a'},{'const':'b'}]})
        self.assertEqual(self.compile(schema)['status'],'error')
