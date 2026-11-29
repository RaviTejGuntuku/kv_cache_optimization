import unittest
from implementation.tests import test_finite as finite
from implementation.tests.test_finite import RUNTIME
from jsonschema import Draft202012Validator
from implementation.probe_generation import probe


class ApplicatorTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_declared_dialect_does_not_change_applicator_language(self):
        for keyword in ['allOf','anyOf','oneOf']:
            schema={keyword:[{'enum':['a','b']},{'enum':['b','c']}]}
            expected={finite.canonical(v) for v in ['a','b','c']
                      if Draft202012Validator(schema).is_valid(v)}
            for uri in ['https://json-schema.org/draft/2020-12/schema',
                        'https://json-schema.org/draft/2020-12/schema#',
                        'http://json-schema.org/draft-07/schema#']:
                declared=dict(schema,**{'$schema':uri})
                compiled=self.compile(declared)
                self.assertEqual(compiled['status'],'compiled',compiled)
                self.assertEqual(finite.Pipeline.enumerate(self,compiled['artifact']),expected)
            rejected=self.compile(dict(schema,**{'$schema':'https://example.com/unknown'}))
            self.assertEqual(rejected['code'],'UNSUPPORTED_DIALECT')

    def test_finite_domains_against_independent_oracle(self):
        for keyword in ['anyOf','allOf','oneOf']:
            schema={keyword:[{'enum':['a','b',None]},{'enum':['b','c',None]}]}
            compiled=self.compile(schema)
            expected=[v for v in ['a','b','c',None] if Draft202012Validator(schema).is_valid(v)]
            self.assertCountEqual(compiled['artifact']['plan']['values'],expected)
        self.assertEqual(self.compile({'oneOf':[{'const':'a'},{'const':'a'}]})['code'],'UNSATISFIABLE_SCHEMA')

    def test_anyof_overlap_is_not_exclusion(self):
        schema={'anyOf':[{'type':'string','minLength':2},{'type':'string','maxLength':4}]}
        artifact=self.compile(schema)['artifact']
        for branch,value in [(0,'hello'),(0,'ab'),(1,'ab'),(1,'')]:
            result=self.call(RUNTIME,artifact,[branch,value])
            self.assertEqual(result['value'],value)
            self.assertTrue(Draft202012Validator(schema).is_valid(value))

    def test_finite_conjunct_bounds_complete_intersection(self):
        cases=[
            ([0,1,2,3,4,'2',None],{'type':'integer','minimum':2,'multipleOf':2}),
            (['','a','aa','ab','b',None],{'type':'string','pattern':'^a[a-z]*$','minLength':2}),
            ([{}, {'a':1}, {'a':2}, {'a':1,'b':2}],
             {'type':'object','properties':{'a':{'const':1}},'required':['a'],
              'additionalProperties':False}),
            ([[],['a'],['a','a'],['a','b'],['b','a']],
             {'type':'array','uniqueItems':True,'contains':{'const':'a'},'minItems':2})]
        for candidates,rule in cases:
            for branches in [[{'enum':candidates},rule],[rule,{'enum':candidates}]]:
                schema={'$schema':'https://json-schema.org/draft/2020-12/schema','allOf':branches}
                validator=Draft202012Validator(schema)
                case=dict(id='finite-conjunct',schema=schema,task='',source='',max_output_bytes=80)
                for value in candidates:
                    self.assertEqual(probe(case,value)['accepted_value'],validator.is_valid(value))
        schema={'allOf':[{'enum':['a','aa']},{'type':'string','minLength':2}], 'maxLength':2}
        self.assertEqual(self.call(RUNTIME,self.compile(schema)['artifact'],[])['value'],'aa')
        schema['maxLength']=1
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_finite_conjunct_keeps_scope_and_policy(self):
        schema={'allOf':[{'const':{'a':1}}, {'additionalProperties':False}]}
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        schema={'allOf':[{'const':'long'}, {'type':'string'}]}
        self.assertEqual(self.compile(schema,3)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        composed={'allOf':[{'enum':['a','b']},{'anyOf':[{'const':'a'},{'const':'b'}]}]}
        # One choice intersected with an explicit finite domain is allowed.
        artifact=self.compile(composed)['artifact']
        self.assertEqual(finite.Pipeline.enumerate(self,artifact),{'"a"','"b"'})
        schema={'anyOf':[{'const':'a'},{'type':'string'}]}
        case=dict(id='unbounded-alternative',schema=schema,task='',source='',max_output_bytes=80)
        self.assertTrue(probe(case,'not-in-the-finite-branch')['accepted_value'])

    def test_oneof_type_partition_and_independent_nested_choice(self):
        schema={'oneOf':[{'type':'string'},{'type':'object','properties':{'x':{'anyOf':[{'const':'a'},{'const':'b'}]}},'required':['x'],'additionalProperties':False}]}
        artifact=self.compile(schema)['artifact']
        self.assertEqual(self.call(RUNTIME,artifact,[0,'s'])['value'],'s')
        self.assertEqual(self.call(RUNTIME,artifact,[1,1])['value'],{'x':'b'})
        self.assertEqual(self.compile({'oneOf':[{'type':'number'},{'type':'integer'}]})['code'],'UNSUPPORTED_COMBINATION')

    def test_budget_dead_branch_and_composition(self):
        schema={'anyOf':[False,{'type':'string','minLength':5},{'const':None}]}
        artifact=self.compile(schema,4)['artifact']
        self.assertEqual(self.call(RUNTIME,artifact,[])['value'],None)
        for schema in [{'anyOf':[]},{'oneOf':[]}]:
            self.assertEqual(self.compile(schema)['code'],'INVALID_SCHEMA')
        self.assertEqual(self.compile({'anyOf':[{'allOf':[{'const':'a'}]}]})['code'],'UNSUPPORTED_COMBINATION')
        self.assertEqual(self.compile({'allOf':[False,{'type':'string'}]})['code'],'UNSATISFIABLE_SCHEMA')
