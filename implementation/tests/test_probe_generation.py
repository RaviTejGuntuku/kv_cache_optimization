import unittest
from decimal import Decimal
from implementation.probe_generation import probe,equal
from implementation.run_benchmark_tasks import calendar_case,cheese_case

class ProbeTests(unittest.TestCase):
    def test_conditional_absence_counterexample(self):
        case=cheese_case()
        self.assertTrue(probe(case,case['expected']['value'])['accepted_value'])
        self.assertFalse(probe(case,{'cave_aisle':'N','affinage_weeks':16})['accepted_value'])
        self.assertTrue(probe(case,{'cave_aisle':'N','affinage_weeks':16,'culture_lineage':'L'})['accepted_value'])

    def test_extra_fields_and_missing_required(self):
        case=calendar_case();value=dict(case['expected']['value'],extra={'nested':True})
        self.assertTrue(probe(case,value)['accepted_value'])
        value.pop('event_date');self.assertFalse(probe(case,value)['accepted_value'])
        self.assertFalse(equal(True,1));self.assertTrue(equal(1,1.0))

    def test_matching_count_is_derived_from_candidate_not_oracle(self):
        case=dict(id='matching',task='Choose colors',source='',max_output_bytes=100,schema={
            'type':'array','items':{'enum':['red','blue']},'minItems':2,'maxItems':2,
            'contains':{'const':'red'},'minContains':1,'maxContains':1})
        self.assertTrue(probe(case,['red','blue'])['accepted_value'])
        self.assertTrue(probe(case,['blue','red'])['accepted_value'])
        self.assertFalse(probe(case,['red','red'])['accepted_value'])

    def test_canonical_uniqueness_preserves_values_not_input_spelling(self):
        case=dict(id='canonical-probe',task='',source='',max_output_bytes=100,
                  numeric_profile=dict(significant_digits=2,min_order=0,max_order=4),schema={
                      'type':'array','uniqueItems':True,'items':{'type':'integer'},'minItems':2,'maxItems':2})
        self.assertTrue(probe(case,[1000,2000])['accepted_value'])
        self.assertFalse(probe(case,[1000,1000])['accepted_value'])
        case['schema']['items']={'type':'object','additionalProperties':False,
            'properties':{'z':{'type':'integer'},'a':{'type':'boolean'}},'required':['z','a']}
        self.assertTrue(probe(case,[{'z':1000,'a':True},{'z':1000,'a':False}])['accepted_value'])
        self.assertFalse(probe(case,[{'z':1000,'a':True},{'a':True,'z':1000}])['accepted_value'])

    def test_schema_branch_fixture_selection(self):
        case=dict(id='branch-probe',task='',source='',max_output_bytes=100,schema={'anyOf':[
            {'type':'string','pattern':'^a+$'},{'type':'string','pattern':'^b+$'}]})
        self.assertTrue(probe(case,'aaa')['accepted_value'])
        self.assertTrue(probe(case,'bbb')['accepted_value'])
        self.assertFalse(probe(case,'ccc')['accepted_value'])

    def test_profile_numeric_alias_is_a_value_not_a_wire_rejection(self):
        case=dict(id='decimal-alias',task='',source='',max_output_bytes=100,
                  numeric_profile=dict(significant_digits=4,min_order=-2,max_order=4),
                  schema={'type':'array','items':{'type':'number'}})
        self.assertTrue(probe(case,[Decimal('598.0'),Decimal('2.00')])['accepted_value'])

    def test_draft4_integer_fixture_spelling(self):
        case=dict(id='draft4-integer',task='',source='',max_output_bytes=100,
                  numeric_profile=dict(significant_digits=2,min_order=0,max_order=4),
                  schema={'$schema':'http://json-schema.org/draft-04/schema#','type':'integer'})
        self.assertTrue(probe(case,1000)['accepted_value'])
        case['schema']={'$schema':'http://json-schema.org/draft-04/schema#','type':'array',
                        'items':{'type':'integer'},'uniqueItems':True,'minItems':2,'maxItems':2}
        self.assertTrue(probe(case,[1000,2000])['accepted_value'])
