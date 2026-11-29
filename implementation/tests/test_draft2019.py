"""Static 2019-09 adaptation checked against the original draft oracle."""
import unittest
from jsonschema import Draft201909Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

DRAFT='https://json-schema.org/draft/2019-09/schema'


class Draft2019Compatibility(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self, fragment, values):
        schema={'$schema':DRAFT,**fragment}
        Draft201909Validator.check_schema(schema)
        result=self.compile(schema)
        self.assertEqual(result['status'],'compiled',result)
        self.assertEqual(result['artifact']['source_schema'],schema)
        oracle=Draft201909Validator(schema)
        for value in values:
            outcome=probe(dict(id='draft2019',schema=schema,task='',source='',max_output_bytes=200),value)
            self.assertEqual(outcome['accepted_value'],oracle.is_valid(value),(value,outcome))

    def test_modern_reference_siblings_and_anchors(self):
        self.check({'$defs':{'value':{'$anchor':'value','enum':['a','b']}},
                    '$ref':'#value','const':'b'},['a','b','c',None])
        result=self.compile({'$schema':DRAFT,'$defs':{'value':{'const':'a'}},
                             '$ref':'#/$defs/value','const':'b'})
        self.assertEqual(result['code'],'UNSATISFIABLE_SCHEMA')

    def test_matching_counts_and_ignored_homogeneous_additional_items(self):
        self.check({'type':'array','items':{'enum':['a','b']},'additionalItems':False,
                    'contains':{'const':'a'},'minContains':1,'maxContains':1,'maxItems':3},
                   [[],['a'],['b'],['a','b'],['a','a'],['b','a','b'],['a','b','b','b']])

    def test_dependencies_and_recursive_static_refs(self):
        self.check({'type':'object','properties':{'a':{'const':True},'b':{'const':True}},
                    'dependentRequired':{'a':['b']},'additionalProperties':False},
                   [{},{'a':True},{'b':True},{'a':True,'b':True}])
        self.check({'type':'object','properties':{'next':{'$ref':'#'}},'additionalProperties':False},
                   [{},{'next':{}},{'next':{'next':{}}},{'next':3},{'wrong':None}])

    def test_unimplemented_dialect_semantics_are_not_reinterpreted(self):
        for fragment in [{'prefixItems':[False]},{'$recursiveAnchor':True},
                         {'type':'array','contains':{'const':'a'},'unevaluatedItems':False},
                         {'type':'object','allOf':[{'properties':{'a':True}}],
                          'unevaluatedProperties':False}]:
            self.assertEqual(self.compile({'$schema':DRAFT,**fragment})['code'],'UNSUPPORTED_DIALECT')

    def test_local_unevaluated_object_keys(self):
        self.check({'type':'object','unevaluatedProperties':False},[{}, {'a':True}])
        self.check({'type':'object','properties':{'a':{'type':'boolean'}},
                    'unevaluatedProperties':False},[{}, {'a':True}, {'a':3}, {'b':True}])
        self.check({'type':'object','properties':{'a':{'type':'boolean'}},
                    'unevaluatedProperties':{'type':'null'}},
                   [{}, {'a':True}, {'b':None}, {'a':False,'b':None}, {'b':True}])

    def test_local_unevaluated_array_positions(self):
        self.check({'type':'array','unevaluatedItems':False},[[], ['a']])
        base={'type':'array','items':[{'const':'head'}],'maxItems':3,
              'unevaluatedItems':False}
        self.check(base,[[], ['head'], ['bad'], ['head',None]])
        self.check(dict(base,additionalItems=True),[[], ['head'], ['head',None], ['head',True,False]])
        self.check(dict(base,additionalItems=False),[[], ['head'], ['head',None]])
        self.check(dict(base,unevaluatedItems={'type':'boolean'}),
                   [[], ['head'], ['head',True], ['head',True,False], ['head',None]])
        self.check({'type':'array','items':{'type':'boolean'},'maxItems':2,
                    'unevaluatedItems':False},[[], [True], [False,True], [None]])

    def test_reached_local_closure_and_nested_children(self):
        self.check({'extra':{'type':'array','unevaluatedItems':False},'$ref':'#/extra'},
                   [[], ['a']])
        self.check({'type':'object','properties':{'xs':{'type':'array',
                    'items':[{'const':'head'}],'unevaluatedItems':False}},
                    'required':['xs'],'unevaluatedProperties':False},
                   [{'xs':[]}, {'xs':['head']}, {'xs':['head',True]}, {'xs':[],'extra':None}])
