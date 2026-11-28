"""Closure rewrites preserve instance languages, not just one witness."""
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class StaticClosureTests(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def check_values(self, schema, values):
        result = self.compile(schema, 128)
        self.assertEqual(result['status'], 'compiled', result)
        validator = Draft202012Validator(schema)
        case = dict(id='static-closure', schema=schema, task='', source='', max_output_bytes=128)
        for value in values:
            with self.subTest(schema=schema, value=value):
                self.assertEqual(probe(case, value)['accepted_value'], validator.is_valid(value))

    def test_object_closure_and_typed_remaining_keys(self):
        base = {'type':'object', 'properties':{'id':{'type':'string'}},
                'unevaluatedProperties':False}
        self.check_values(base, [{}, {'id':'a'}, {'id':True}, {'extra':'a'}, {'id':'a','extra':True}])
        self.check_values(dict(base, unevaluatedProperties={'type':'boolean'}),
                          [{}, {'id':'a'}, {'extra':True}, {'extra':'a'}, {'id':'a','extra':False}])
        self.check_values(dict(base, additionalProperties={'type':'boolean'}),
                          [{}, {'id':'a','extra':True}, {'extra':'bad'}])

    def test_positional_closure_and_typed_tail(self):
        base = {'type':'array', 'prefixItems':[{'type':'string'}], 'unevaluatedItems':False}
        self.check_values(base, [[], ['a'], [True], ['a',False]])
        self.check_values(dict(base, unevaluatedItems={'type':'boolean'}),
                          [[], ['a'], ['a',True,False], ['a','bad'], [True]])
        self.check_values(dict(base, items={'type':'boolean'}),
                          [[], ['a'], ['a',True], ['a','bad']])
        self.check_values({'type':'array','unevaluatedItems':{'type':'boolean'}},
                          [[], [True,False], ['a']])

    def test_type_applicability_and_independent_nested_scope(self):
        self.check_values({'type':['array','null'], 'unevaluatedItems':False},
                          [None, [], [True], False])
        self.check_values({'type':['object','null'], 'unevaluatedProperties':False},
                          [None, {}, {'x':True}, False])
        self.check_values({'type':'object','properties':{'child':{
            'type':'object','properties':{'name':{'type':'string'}},'unevaluatedProperties':False}},
            'unevaluatedProperties':False},
            [{}, {'child':{}}, {'child':{'name':'a'}}, {'name':'a'}, {'child':{'extra':True}}])

    def test_pattern_keys_and_required_undeclared_keys(self):
        self.check_values({'type':'object','patternProperties':{'^x_':{'type':'string'}},
                           'unevaluatedProperties':False},
                          [{}, {'x_a':'a'}, {'x_a':True}, {'other':'a'}])
        self.assertEqual(self.compile({'type':'object','required':['missing'],
                                      'unevaluatedProperties':False})['code'], 'UNSATISFIABLE_SCHEMA')

    def test_annotation_dependent_scopes_remain_explicit_errors(self):
        schemas = [
            {'type':'object','anyOf':[{'properties':{'x':True}},{'properties':{'y':True}}],
             'unevaluatedProperties':False},
            {'type':'array','contains':{'type':'string'},'unevaluatedItems':False},
        ]
        for schema in schemas:
            with self.subTest(schema=schema):
                result = self.compile(schema)
                self.assertEqual(result['status'], 'error', result)
                self.assertIn(result['code'], ['CONSTRUCTION_UNAVAILABLE','UNSUPPORTED_COMBINATION'])

    def test_static_reference_to_closed_schema(self):
        self.check_values({'$defs':{'record':{'type':'object','properties':{'x':{'type':'string'}},
                                             'unevaluatedProperties':False}}, '$ref':'#/$defs/record'},
                          [{}, {'x':'a'}, {'x':True}, {'y':'a'}])

    def test_conjunction_evaluated_names_and_original_closed_scopes(self):
        schema={'type':'object','properties':{'y':{'type':'boolean'}},
                'allOf':[{'properties':{'x':{'type':'string'}}}],
                'unevaluatedProperties':False}
        values=[{}, {'x':'a'}, {'y':True}, {'x':'a','y':False}, {'extra':True}, {'x':True}]
        self.check_values(schema,values)
        schema['allOf'][0]['additionalProperties']=False
        self.check_values(schema,values)
        schema['allOf'][0]['additionalProperties']=True
        self.check_values(schema,values+[{'extra':123,'x':'a'}])

    def test_typed_closure_nested_conjunction_and_reference(self):
        schema={'type':'object','allOf':[{'allOf':[{'properties':{'x':{'type':'string'}}}]}],
                'unevaluatedProperties':{'type':'boolean'}}
        self.check_values(schema,[{}, {'x':'a'}, {'x':True}, {'extra':True},
                                  {'x':'a','extra':False}, {'extra':'bad'}])
        schema={'$defs':{'base':{'properties':{'x':{'type':'string'}}}},
                'type':'object','$ref':'#/$defs/base','unevaluatedProperties':False}
        self.check_values(schema,[{}, {'x':'a'}, {'x':True}, {'extra':True}])

    def test_deterministic_prefix_annotations_across_conjuncts(self):
        schema={'type':'array','allOf':[{'prefixItems':[{'type':'string'}]},
                {'prefixItems':[True,{'type':'boolean'}]}],'unevaluatedItems':False}
        self.check_values(schema,[[],['a'],['a',True],['a',False],['a','bad'],
                                  ['a',True,None],[True]])
        schema['unevaluatedItems']={'type':'null'}
        self.check_values(schema,[[],['a',True,None],['a',True,'bad'],['a',False,None,None]])
        schema={'type':'array','$defs':{'prefix':{'prefixItems':[{'type':'string'}]}},
                '$ref':'#/$defs/prefix','unevaluatedItems':False}
        self.check_values(schema,[[],['a'],['a',True],[True]])

    def test_constant_matching_annotations(self):
        self.check_values({'type':'array','contains':True,'unevaluatedItems':False},
                          [[],[None],['a',True],False])
        self.check_values({'type':'array','contains':False,'minContains':0,'unevaluatedItems':False},
                          [[],[None],['a',True]])
