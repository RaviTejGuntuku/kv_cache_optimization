"""Obsolete assertions are annotations under explicitly selected 2020-12."""
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

DIALECT='https://json-schema.org/draft/2020-12/schema'


class ObsoleteAnnotations(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def assert_values(self,schema,values):
        compiled=self.compile(schema)
        self.assertEqual(compiled['status'],'compiled',compiled)
        self.assertEqual(compiled['artifact']['source_schema'],schema)
        case=dict(id='obsolete-annotation',schema=schema,task='',source='',max_output_bytes=128)
        for value in values:
            self.assertEqual(probe(case,value)['accepted_value'],
                             Draft202012Validator(schema).is_valid(value),(schema,value))

    def test_additional_items_never_closes_202012_array(self):
        for annotation in [False,{'type':'string'}, {'$ref':'#/missing','items':17}]:
            schema={'$schema':DIALECT,'type':'array','items':{'type':'integer'},
                    'maxItems':3,'additionalItems':annotation}
            self.assert_values(schema,[[],[1],[1,2],['bad']])

    def test_dependencies_annotation_does_not_require_a_field(self):
        schema={'$schema':DIALECT,'type':'object','properties':{'a':{'const':1},'b':{'const':2}},
                'additionalProperties':False,'dependencies':{'a':['b']}}
        self.assert_values(schema,[{}, {'a':1},{'b':2},{'a':1,'b':2},{'a':2}])
        schema['dependentRequired']={'a':['b']}
        self.assert_values(schema,[{}, {'a':1},{'b':2},{'a':1,'b':2}])

    def test_annotation_beside_reference_does_not_add_conjunct(self):
        schema={'$schema':DIALECT,'$defs':{'v':{'const':[1,2]}},'$ref':'#/$defs/v',
                'additionalItems':False,'dependencies':{'a':{'$ref':'#/missing'}}}
        compiled=self.compile(schema)
        self.assertEqual(compiled['status'],'compiled',compiled)
        self.assertEqual(self.call(finite.RUNTIME,compiled['artifact'],[])['value'],[1,2])

    def test_legacy_tuple_adapter_still_enforces_additional_items(self):
        schema={'$schema':'http://json-schema.org/draft-07/schema#','type':'array',
                'items':[{'const':1}],'additionalItems':False}
        compiled=self.compile(schema)
        self.assertEqual(compiled['status'],'compiled',compiled)
        case=dict(id='legacy-control',schema=schema,task='',source='',max_output_bytes=128)
        self.assertTrue(probe(case,[1])['accepted_value'])
        self.assertFalse(probe(case,[1,2])['accepted_value'])
