from decimal import Decimal, localcontext
import unittest
from implementation.schema_validation import validator_for


class ExactOracleTests(unittest.TestCase):
    def test_pattern_keys_and_additional_properties_use_ecmascript(self):
        schema={'type':'object','patternProperties':{r'^\d+$':{'type':'integer'}},'additionalProperties':False}
        oracle=validator_for(schema)
        self.assertTrue(oracle.is_valid({'12':3}))
        self.assertFalse(oracle.is_valid({'12':'wrong'}))
        # Python re treats this Arabic-Indic digit as \d; ECMAScript does not.
        self.assertFalse(oracle.is_valid({'١':3}))
        schema['additionalProperties']={'type':'string'}
        oracle=validator_for(schema)
        self.assertTrue(oracle.is_valid({'١':'extra'}))
        self.assertFalse(oracle.is_valid({'١':3}))

    def test_pattern_keys_use_search_and_all_overlapping_rules(self):
        schema={'patternProperties':{'x':{'type':'integer'},'^x':{'minimum':2}},
                'properties':{'declared':{'type':'boolean'}},'additionalProperties':False}
        oracle=validator_for(schema)
        self.assertTrue(oracle.is_valid({'ax':1,'x':2,'declared':True}))
        self.assertFalse(oracle.is_valid({'x':1}))
        self.assertFalse(oracle.is_valid({'ax':'wrong'}))
        self.assertFalse(oracle.is_valid({'unknown':1}))

    def test_integer_values_in_decimal_or_exponent_notation(self):
        validator=validator_for({'type':'integer'})
        for value in [Decimal('1.00'),Decimal('1e100'),0,12,1.0]:
            self.assertTrue(validator.is_valid(value),value)
        for value in [Decimal('1e-100'),Decimal('9007199254740993.1'),True,'1']:
            self.assertFalse(validator.is_valid(value),value)

    def test_multiple_is_independent_of_decimal_context_precision(self):
        validator=validator_for({'type':'number','multipleOf':Decimal('0.1')})
        with localcontext() as context:
            context.prec=3
            self.assertTrue(validator.is_valid(Decimal('0.3')))
            self.assertFalse(validator.is_valid(Decimal('0.30000000000000000000001')))
            self.assertTrue(validator.is_valid(Decimal('123456789012345678901234567890.1')))
        self.assertFalse(validator_for({'type':'number','multipleOf':Decimal('0.03')}).is_valid(Decimal('1')))

    def test_ref_and_union_keep_exact_integer_semantics(self):
        schema={'$defs':{'amount':{'type':'integer'}},'anyOf':[{'$ref':'#/$defs/amount'},{'type':'null'}]}
        self.assertTrue(validator_for(schema).is_valid(Decimal('1e20')))
        self.assertFalse(validator_for(schema).is_valid(Decimal('0.01')))
