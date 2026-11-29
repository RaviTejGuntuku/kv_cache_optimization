"""Dialect-only selection must not confuse instance payloads with schemas."""
import unittest
from benchmarking.grammar_headroom.draft202012_scope import classify

class CorpusDialectScope(unittest.TestCase):
    def test_modern_aliases_and_application_default(self):
        for schema in [True,False,{}, {'type':'string'},
                       {'$schema':'https://json-schema.org/draft/2020-12/schema'},
                       {'$schema':'http://json-schema.org/draft/2020-12/schema#'}]:
            self.assertTrue(classify(schema)['active'],schema)

    def test_no_guessing_legacy_unversioned_or_custom(self):
        for uri in ['http://json-schema.org/draft-07/schema#',
                    'https://json-schema.org/draft/2019-09/schema',
                    'http://json-schema.org/schema#','https://example.org/schema',
                    'https://json-schema.org/2020-12/schema','http://[',None]:
            self.assertFalse(classify({'$schema':uri})['active'],uri)

    def test_nested_dialects_are_archived(self):
        old={'$schema':'http://json-schema.org/draft-04/schema#'}
        for schema in [{'$defs':{'x':old}}, {'properties':{'x':old}},
                       {'items':[old]}, {'allOf':[old]}]:
            self.assertEqual(classify(schema)['category'],'nested_other_dialect')

    def test_instance_annotations_are_not_dialects(self):
        old={'$schema':'http://json-schema.org/draft-04/schema#'}
        for schema in [{'const':old},{'enum':[old]},{'default':old},{'examples':[old]},
                       {'properties':{'$schema':{'type':'string'}}}]:
            self.assertTrue(classify(schema)['active'],schema)

    def test_referenced_extension_and_cycles(self):
        old={'$schema':'http://json-schema.org/draft-04/schema#'}
        self.assertFalse(classify({'extra':old,'$ref':'#/extra'})['active'])
        self.assertTrue(classify({'$ref':'#/$defs/a','$defs':{'a':{'$ref':'#/$defs/a'}}})['active'])

    def test_missing_schema_is_not_syntax_or_support_certification(self):
        self.assertTrue(classify({'type':'definitely-not-a-type'})['active'])
        self.assertTrue(classify({'$dynamicRef':'#node'})['active'])
