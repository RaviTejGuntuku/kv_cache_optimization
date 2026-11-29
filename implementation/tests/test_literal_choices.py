"""Finite JSON candidates: exact values, sibling filtering, no runtime repair."""
import json
import unittest
from decimal import Decimal
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import parse_json,exact_json,invoke,compile_schema,prompt_packet

class LiteralChoices(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def exact_compile(self,text,budget=4096,profile=None):
        path=self.path/'schema.json';path.write_text(text)
        return compile_schema(path,budget,profile)

    def exact_run(self,artifact,answers):
        source=self.path/'artifact.json';source.write_text(exact_json(artifact))
        target=self.path/'answers.json';target.write_text(json.dumps(answers))
        return invoke(finite.RUNTIME,source,target)

    def test_exact_numbers_and_semantic_duplicates(self):
        schema='{"enum":[1,1.0,1e0,true,9007199254740993,0.100000000000000000001]}'
        artifact=self.exact_compile(schema)['artifact']
        pending=self.exact_run(artifact,[])
        self.assertEqual(len(pending['options']),4)
        expected=[1,True,9007199254740993,Decimal('0.100000000000000000001')]
        for index,value in enumerate(expected):
            actual=self.exact_run(artifact,[index])['value']
            self.assertEqual(actual,value)
            self.assertEqual(isinstance(actual,bool),isinstance(value,bool))
        self.assertEqual(self.exact_run(artifact,[4])['code'],'MODEL_OUTPUT_INVALID')
        self.assertEqual(self.exact_compile('{"const":1.0,"enum":[1]}')['status'],'compiled')

    def test_structured_choices_and_object_order_equality(self):
        schema={'enum':[{'b':2,'a':[True,None]},{'a':[True,None],'b':2.0},[1,2],{'a':[False]}]}
        artifact=self.compile(schema)['artifact'];pending=self.call(finite.RUNTIME,artifact,[])
        self.assertEqual(len(pending['options']),3)
        for index,value in enumerate([schema['enum'][0],[1,2],{'a':[False]}]):
            self.assertEqual(self.call(finite.RUNTIME,artifact,[index])['value'],value)
        packet=prompt_packet(dict(id='literal',schema=schema,task='',source='',max_output_bytes=4096),pending,0)
        self.assertEqual(packet['options'][0]['value'],schema['enum'][0])

    def test_sibling_constraints_are_checked_before_choice(self):
        schemas=[
            ({'enum':[1,2,3,4],'type':'integer','minimum':2,'multipleOf':2},[2,4]),
            ({'enum':[{}, {'x':1},{'x':'v'},{'x':'v','y':2}], 'type':'object','required':['x'],
              'properties':{'x':{'type':'string'}},'additionalProperties':False},[{'x':'v'}]),
            ({'enum':[[1,1],[1,2],[]],'type':'array','minItems':1,'uniqueItems':True,
              'contains':{'const':2}},[[1,2]]),
            ({'enum':[{'a':1},{'a':1,'b':2},{}],'type':'object','dependentRequired':{'a':['b']}},[{'a':1,'b':2},{}]),
        ]
        for schema,values in schemas:
            artifact=self.compile(schema)['artifact']
            for i,value in enumerate(values):
                self.assertEqual(self.call(finite.RUNTIME,artifact,[] if len(values)==1 else [i])['value'],value)
        self.assertEqual(self.compile({'enum':[1,3],'multipleOf':2})['code'],'UNSATISFIABLE_SCHEMA')
        artifact=self.compile({'enum':[{}, {'extra':True}], 'unevaluatedProperties':False})['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['value'],{})

    def test_profile_limits_and_exact_byte_boundaries(self):
        profile=dict(significant_digits=2,min_order=-2,max_order=3)
        schema='{"enum":[{"v":1.23},{"v":12},{"v":10000}]}'
        artifact=self.exact_compile(schema,profile=profile)['artifact']
        self.assertEqual(self.exact_run(artifact,[])['value'],{'v':12})
        self.assertEqual(self.exact_compile('{"const":1.23}',profile=profile)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.exact_compile('{"const":1.2}',budget=3)['status'],'compiled')
        self.assertEqual(self.exact_compile('{"const":1.2}',budget=2)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.exact_run(self.exact_compile('{"const":1e400}')['artifact'],[])['value'],Decimal('1e400'))

    def test_literal_arrays_remain_available_in_nested_generation(self):
        schema={'type':'array','minItems':2,'maxItems':2,'items':{'enum':[{'x':1},[2]]}}
        case=dict(id='nested-literal',schema=schema,task='',source='',max_output_bytes=100)
        self.assertTrue(probe(case,[{'x':1},[2]])['accepted_value'])
        self.assertFalse(probe(case,[{'x':2},[2]])['accepted_value'])

    def test_every_candidate_agrees_with_independent_validator(self):
        candidates=[None,False,0,1,2,3,'a','bb',[],[1],[1,1],[1,2],{},
                    {'x':1},{'x':2},{'x':2,'y':True}]
        assertions=[
            {'not':{'enum':[False,1,{'x':1}]}},
            {'if':{'type':'object'},'then':{'required':['x']},
             'else':{'not':{'type':'null'}}},
            {'type':'array','items':{'type':'integer'},'uniqueItems':True,
             'contains':{'const':1},'minContains':1,'maxContains':1},
            {'type':'object','properties':{'x':{'minimum':2}},
             'dependentRequired':{'x':['y']}},
            {'type':['string','integer'],'minLength':2,'minimum':2},
        ]
        for assertion in assertions:
            schema=dict(enum=candidates,**assertion)
            validator=Draft202012Validator(schema)
            case=dict(id='literal-oracle',schema=schema,task='',source='',max_output_bytes=100)
            for candidate in candidates:
                with self.subTest(assertion=assertion,candidate=candidate):
                    self.assertEqual(probe(case,candidate)['accepted_value'],
                                     validator.is_valid(candidate))

    def test_isolated_applicators_use_exact_json_equality(self):
        branches=[{'enum':[1,True,{'a':1,'b':2},[1,2],'left']},
                  {'enum':[1.0,{'b':2.0,'a':1.0},[2,1],'right']}]
        candidates=[1,True,False,{'b':2,'a':1},[1,2],[2,1],'left','right',None]
        for keyword in ['allOf','anyOf','oneOf']:
            schema={keyword:branches}
            validator=Draft202012Validator(schema)
            case=dict(id='finite-applicator',schema=schema,task='',source='',max_output_bytes=100)
            for candidate in candidates:
                with self.subTest(keyword=keyword,candidate=candidate):
                    self.assertEqual(probe(case,candidate)['accepted_value'],validator.is_valid(candidate))
        for keyword in ['allOf','oneOf']:
            branches=[{'enum':[1,2]},{'enum':[3,4]}] if keyword=='allOf' else [{'const':1},{'const':1.0}]
            self.assertEqual(self.compile({keyword:branches})['code'],'UNSATISFIABLE_SCHEMA')

    def test_mixed_scalar_and_literal_applicators_and_limits(self):
        schema={'oneOf':[{'enum':['a',True]},{'enum':[True,1,2]}]}
        case=dict(id='mixed-finite',schema=schema,task='',source='',max_output_bytes=100)
        for candidate in ['a',True,1,2,False]:
            self.assertEqual(probe(case,candidate)['accepted_value'],Draft202012Validator(schema).is_valid(candidate))
        schema={'anyOf':[{'const':{'long':'value'}},{'const':2}]}
        artifact=self.compile(schema,budget=1)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['value'],2)
        schema={'allOf':[{'anyOf':[{'const':1},{'const':2}]},{'enum':[1,2]}]}
        self.assertEqual(finite.Pipeline.enumerate(self,self.compile(schema)['artifact']),{'1','2'})

    def test_finite_object_names_and_counts(self):
        candidates=[{}, {'x':1},{'xx':2},{'x':1,'y':2},{'x':1,'y':2,'z':3},
                    {'bad':1},42,[]]
        assertions=[
            {'minProperties':1,'maxProperties':2},
            {'propertyNames':{'enum':['x','y']}},
            {'propertyNames':False},
            {'propertyNames':{'type':'integer'}},
            {'minProperties':1,'propertyNames':{'pattern':'^[xy]+$','maxLength':1}},
        ]
        for assertion in assertions:
            schema=dict(enum=candidates,**assertion)
            case=dict(id='finite-object-keys',schema=schema,task='',source='',max_output_bytes=100)
            for candidate in candidates:
                with self.subTest(assertion=assertion,candidate=candidate):
                    self.assertEqual(probe(case,candidate)['accepted_value'],
                                     Draft202012Validator(schema).is_valid(candidate))
        schema={'enum':[{}, {'x':1}], 'type':'object','minProperties':2}
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_scalar_enums_filter_all_supported_siblings(self):
        candidates=['a','bb','ccc',True,False,None]
        assertions=[
            {'anyOf':[{'type':'string','minLength':2},{'const':True}]},
            {'oneOf':[{'type':'string'},{'enum':['a',True]}]},
            {'allOf':[{'type':'string'},{'minLength':2}]},
            {'if':{'type':'string'},'then':{'minLength':2},'else':{'const':None}},
            {'not':{'enum':['a',False]}},
            {'required':['unused'],'additionalProperties':False,'minItems':3},
        ]
        for assertion in assertions:
            schema=dict(enum=candidates,**assertion)
            case=dict(id='scalar-enum-siblings',schema=schema,task='',source='',max_output_bytes=100)
            for candidate in candidates:
                with self.subTest(assertion=assertion,candidate=candidate):
                    self.assertEqual(probe(case,candidate)['accepted_value'],
                                     Draft202012Validator(schema).is_valid(candidate))
        artifact=self.compile({'enum':['bb','a','bb'],'minLength':1})['artifact']
        self.assertEqual(artifact['plan']['values'],['bb','a'])

    def test_finite_positional_arrays_use_items_only_after_prefix(self):
        candidates=[[],[1],[1,'a'],[1,'a',True],[1,'a',1],[1,1],['bad'],42]
        assertions=[
            {'prefixItems':[{'type':'integer'},{'type':'string'}],'items':False},
            {'prefixItems':[{'type':'integer'},{'type':'string'}],'items':{'type':'boolean'}},
            {'prefixItems':[{'type':'integer'}],'items':{'type':'integer'},'uniqueItems':True},
            {'prefixItems':[{'const':1}],'contains':{'const':1},'minContains':2,'maxContains':2},
            {'prefixItems':[False],'items':False},
        ]
        for assertion in assertions:
            schema=dict(enum=candidates,**assertion)
            case=dict(id='finite-tuples',schema=schema,task='',source='',max_output_bytes=100)
            for candidate in candidates:
                with self.subTest(assertion=assertion,candidate=candidate):
                    self.assertEqual(probe(case,candidate)['accepted_value'],
                                     Draft202012Validator(schema).is_valid(candidate))

    def test_empty_applicator_arrays_are_invalid_even_with_enum(self):
        from jsonschema.exceptions import SchemaError
        for keyword in ['allOf','anyOf','oneOf','prefixItems']:
            schema={'enum':[[],1,'a'],keyword:[]}
            with self.assertRaises(SchemaError):Draft202012Validator.check_schema(schema)
            self.assertEqual(self.compile(schema)['code'],'INVALID_SCHEMA')
