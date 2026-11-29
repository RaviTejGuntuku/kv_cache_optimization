"""The independent regex oracle follows Unicode AdvanceStringIndex."""
import unittest
from implementation.schema_validation import _ecma_pattern_matches,validator_for


class EcmaSearchTests(unittest.TestCase):
    def test_search_never_starts_inside_a_surrogate_pair(self):
        for pattern in [r'\B',r'(\B)+',r'\B\B']:
            self.assertFalse(_ecma_pattern_matches(pattern,'a😀a'))
            self.assertFalse(_ecma_pattern_matches(pattern,'aéa'))
            self.assertTrue(_ecma_pattern_matches(pattern,'aa'))
            self.assertTrue(_ecma_pattern_matches(pattern,'😀'))
        self.assertTrue(_ecma_pattern_matches(r'\bcat\b','écaté'))
        self.assertTrue(_ecma_pattern_matches(r'\B',''))
        self.assertFalse(_ecma_pattern_matches(r'\b',''))

    def test_anchors_and_consuming_search_keep_their_meaning(self):
        for pattern,value,expected in [('^a','ba',False),('a$','ab',False),('a','ba',True),
                                       (r'\B.','a😀a',False),('😀a','b😀a',True),
                                       ('^😀a$','😀a',True),('^😀a$','b😀a',False)]:
            self.assertEqual(_ecma_pattern_matches(pattern,value),expected)

    def test_pattern_and_pattern_properties_use_same_oracle(self):
        self.assertFalse(validator_for({'pattern':r'\B'}).is_valid('a😀a'))
        schema={'type':'object','patternProperties':{r'\B':{'type':'integer'}},'additionalProperties':False}
        self.assertFalse(validator_for(schema).is_valid({'a😀a':1}))
        self.assertTrue(validator_for(schema).is_valid({'aa':1}))
