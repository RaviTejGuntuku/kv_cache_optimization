"""Independent oracle bounds compare JSON numbers with exact decimal semantics."""
from decimal import Decimal
import unittest

from implementation.schema_validation import validator_for


class NumericValidationBounds(unittest.TestCase):
    def test_inclusive_decimal_boundary_is_equal(self):
        for keyword in ('minimum', 'maximum'):
            with self.subTest(keyword=keyword):
                validator = validator_for({'type': 'number', keyword: 1.2})
                self.assertTrue(validator.is_valid(Decimal('1.200')))

    def test_decimal_beyond_boundary_is_not_rounded(self):
        self.assertFalse(validator_for({'maximum': 1.2}).is_valid(
            Decimal('1.2000000000000000001')))
        self.assertFalse(validator_for({'minimum': 1.2}).is_valid(
            Decimal('1.1999999999999999999')))

    def test_exclusive_decimal_boundary_rejects_equal(self):
        for keyword in ('exclusiveMinimum', 'exclusiveMaximum'):
            with self.subTest(keyword=keyword):
                self.assertFalse(validator_for({keyword: 1.2}).is_valid(Decimal('1.200')))
        self.assertTrue(validator_for({'exclusiveMinimum': 1.2}).is_valid(
            Decimal('1.2000000000000000001')))
        self.assertTrue(validator_for({'exclusiveMaximum': 1.2}).is_valid(
            Decimal('1.1999999999999999999')))

    def test_large_integer_bounds_do_not_use_float(self):
        bound = 10**100 + 1
        validator = validator_for({'type': 'integer', 'minimum': bound, 'maximum': bound})
        self.assertTrue(validator.is_valid(bound))
        self.assertFalse(validator.is_valid(bound - 1))
        self.assertFalse(validator.is_valid(bound + 1))

    def test_numeric_keywords_do_not_apply_to_other_types(self):
        validator = validator_for({'minimum': 1.2, 'exclusiveMaximum': 1.3})
        for value in (None, True, '1.2', [], {}):
            with self.subTest(value=value):
                self.assertTrue(validator.is_valid(value))

    def test_draft4_boolean_exclusivity_is_preserved(self):
        dialect = 'http://json-schema.org/draft-04/schema#'
        for keyword, exclusive in (('minimum', 'exclusiveMinimum'), ('maximum', 'exclusiveMaximum')):
            with self.subTest(keyword=keyword):
                schema = {'$schema': dialect, keyword: 1.2, exclusive: True}
                self.assertFalse(validator_for(schema).is_valid(Decimal('1.200')))
                schema[exclusive] = False
                self.assertTrue(validator_for(schema).is_valid(Decimal('1.200')))

    def test_const_enum_recursive_decimal_equality(self):
        expected = {'numbers': [1.2, 10**100 + 1], 'flag': True}
        value = {'flag': True, 'numbers': [Decimal('12e-1'), 10**100 + 1]}
        for schema in ({'const': expected}, {'enum': [expected]}):
            with self.subTest(schema=schema):
                self.assertTrue(validator_for(schema).is_valid(value))
                changed = {'flag': True, 'numbers': [Decimal('1.2000000000000000001'), 10**100 + 1]}
                self.assertFalse(validator_for(schema).is_valid(changed))

    def test_boolean_and_number_remain_distinct(self):
        for schema, value in (({'const': True}, 1), ({'const': 1}, True),
                              ({'enum': [False]}, 0), ({'enum': [0]}, False)):
            with self.subTest(schema=schema):
                self.assertFalse(validator_for(schema).is_valid(value))
        self.assertTrue(validator_for({'uniqueItems': True}).is_valid([True, 1, False, 0]))

    def test_uniqueness_compares_nested_numbers_exactly(self):
        validator = validator_for({'uniqueItems': True})
        self.assertFalse(validator.is_valid([1.2, Decimal('1.200')]))
        self.assertFalse(validator.is_valid([
            {'a': [1.2], 'b': True}, {'b': True, 'a': [Decimal('12e-1')]}]))
        self.assertTrue(validator.is_valid([1.2, Decimal('1.2000000000000000001')]))

    def test_error_metadata_keeps_keyword_and_path(self):
        validator = validator_for({'properties': {'x': {'maximum': 1.2}}})
        error = next(validator.iter_errors({'x': Decimal('1.21')}))
        self.assertEqual(error.validator, 'maximum')
        self.assertEqual(list(error.path), ['x'])
        self.assertEqual(list(error.schema_path), ['properties', 'x', 'maximum'])


if __name__ == '__main__':
    unittest.main()
