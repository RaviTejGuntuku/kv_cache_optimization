import unittest
from jsonschema import Draft202012Validator, SchemaError
from implementation.draft202012_import import reinterpret, URI


class DraftImportTests(unittest.TestCase):
    def test_schema_locations_but_not_literals_or_property_names(self):
        literal = {'$schema': 'literal-data'}
        source = {'$schema': 'old', 'const': literal,
                  'properties': {'$schema': {'type': 'string'},
                                 'nested': {'$schema': 'old', 'type': 'integer'}}}
        effective, declarations = reinterpret(source)
        self.assertEqual(effective['const'], literal)
        self.assertEqual(effective['properties']['$schema'], {'type': 'string'})
        self.assertEqual(effective['properties']['nested']['$schema'], URI)
        self.assertEqual(len(declarations), 2)
        self.assertEqual(source['$schema'], 'old')

    def test_legacy_assertions_not_translated(self):
        for source in [{'items': [{'type': 'string'}]}, {'exclusiveMinimum': True}]:
            effective, _ = reinterpret(source)
            with self.assertRaises(SchemaError):
                Draft202012Validator.check_schema(effective)

    def test_ref_siblings_use_2020_semantics(self):
        effective, _ = reinterpret({'$schema': 'http://json-schema.org/draft-07/schema#',
            '$defs': {'s': {'type': 'string'}}, '$ref': '#/$defs/s', 'maxLength': 2})
        validator = Draft202012Validator(effective)
        self.assertTrue(validator.is_valid('ab'))
        self.assertFalse(validator.is_valid('abc'))


if __name__ == '__main__':
    unittest.main()
