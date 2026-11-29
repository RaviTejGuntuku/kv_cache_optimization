"""Draft-06 compatibility uses its original oracle, including reference semantics."""
import unittest
from jsonschema import Draft6Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

DRAFT6='http://json-schema.org/draft-06/schema#'


class Draft6Compatibility(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self, fragment, values):
        schema={'$schema':DRAFT6,**fragment}
        Draft6Validator.check_schema(schema)
        result=self.compile(schema)
        self.assertEqual(result['status'],'compiled',result)
        self.assertEqual(result['artifact']['source_schema'],schema)
        oracle=Draft6Validator(schema)
        for value in values:
            actual=probe(dict(id='draft6',schema=schema,task='',source='',max_output_bytes=200),value)
            self.assertEqual(actual['accepted_value'],oracle.is_valid(value),(value,actual))

    def test_exclusive_bounds_boolean_schema_and_presence(self):
        self.check({'type':'integer','minimum':0,'exclusiveMaximum':3},[-1,0,1,1.0,2,3,'1',True])
        self.check({'type':'object','properties':{'x':{'const':'yes'},'y':True},
                    'dependencies':{'x':{'required':['y']}},'additionalProperties':False},
                   [{},{'x':'yes'},{'x':'yes','y':None},{'y':3},{'x':'no','y':3}])

    def test_reference_siblings_and_named_identifiers(self):
        self.check({'definitions':{'value':{'const':'yes'}},'$ref':'#/definitions/value',
                    'const':'no'},['yes','no',None])
        self.check({'definitions':{'value':{'$id':'#value','enum':['a','b']}},
                    '$ref':'#value'},['a','b','c'])

    def test_post_draft6_keywords_and_hidden_targets_are_not_enforced(self):
        for fragment in [{'if':{'const':'x'},'then':False},{'prefixItems':[False]},
                         {'dependentRequired':{'x':['y']}}]:
            self.assertEqual(self.compile({'$schema':DRAFT6,**fragment})['code'],'UNSUPPORTED_DIALECT')
        schema={'$schema':DRAFT6,'extra':{'if':{'const':'x'},'then':False},'$ref':'#/extra'}
        self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_DIALECT')

    def test_recursive_legacy_schema(self):
        schema={'$schema':DRAFT6,'definitions':{'node':{'anyOf':[{'type':'null'},
                    {'type':'object','properties':{'next':{'$ref':'#/definitions/node'}},
                     'required':['next'],'additionalProperties':False}]}},'$ref':'#/definitions/node'}
        artifact=self.compile(schema)['artifact']
        # Replay native branch indices: the generic probe's standalone branch
        # validator cannot resolve recursive references back into this root.
        for depth in range(4):
            result=self.call(finite.RUNTIME,artifact,[1]*depth+[0])
            expected=None
            for _ in range(depth):expected={'next':expected}
            self.assertEqual(result['value'],expected)
            self.assertTrue(Draft6Validator(schema).is_valid(result['value']))
