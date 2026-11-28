from decimal import Decimal
import unittest
from implementation.grouped_filler import GroupedRecords,scalar_wire,flat_record
from implementation.live_pilot import execute


class GroupedFillerTests(unittest.TestCase):
    def case(self):
        return dict(id='group',schema={'type':'array','minItems':1,'maxItems':1,'items':{
            'type':'object','properties':{'id':{'type':'string'},'year':{'type':'integer','minimum':1800,'maximum':2026},
            'role':{'type':'string','enum':['a','b']}},'required':['id','year']}},
            task='Extract the one record.',source='',max_output_bytes=8192,
            numeric_profile=dict(significant_digits=16,min_order=-12,max_order=12))

    def run_group(self,wire,case=None):
        calls=[]
        def provider(packet,decision):
            calls.append((packet,decision))
            return dict(wire='1' if decision['kind']=='COUNT' else wire,metadata=dict(output_tokens=3))
        filler=GroupedRecords(provider)
        return filler.finish(execute(case or self.case(),filler)),calls

    def test_one_model_record_projects_values_choices_and_extra_fields(self):
        result,calls=self.run_group('{"id":"first","year":1998.0,"role":"b"}')
        self.assertEqual(result['result']['value'],[dict(id='first',year=1998,role='b')])
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][0]['target'],'/0')
        self.assertEqual(calls[0][0]['schema_constraints']['local']['type'],'object')
        self.assertTrue(any(t['backend'].get('group_reuse') for t in result['trace']))
        self.assertEqual(sum(t['backend'].get('output_tokens',0) for t in result['trace']),3)

    def test_invalid_group_is_terminal_without_repair_or_retry(self):
        result,calls=self.run_group('{"id":"first","year":1700}')
        self.assertEqual(result['result']['code'],'MODEL_OUTPUT_INVALID')
        self.assertNotIn('value',result['result']);self.assertEqual(len(calls),1)

    def test_profile_pruned_value_cannot_silently_become_null(self):
        case=self.case();item=case['schema']['items']
        item['properties']['year']={'type':['number','null'],'minimum':0.00001,'maximum':0.00001}
        case['numeric_profile']=dict(significant_digits=2,min_order=-2,max_order=2)
        result,calls=self.run_group('{"id":"first","year":0.00001}',case)
        self.assertEqual(result['result']['code'],'MODEL_OUTPUT_INVALID')
        self.assertNotIn('value',result['result'])

    def test_exact_number_normalization_and_narrow_eligibility(self):
        for value in ['15.0','-0.00003','123456789012345678901234567890123.00','1e100000']:
            self.assertEqual(Decimal(scalar_wire(Decimal(value))),Decimal(value))
        self.assertEqual(scalar_wire(Decimal('1000.0')),'1e3')
        self.assertEqual(scalar_wire(1000000000000),'1e12')
        self.assertEqual(scalar_wire(True),'true')
        item=self.case()['schema']['items'];self.assertTrue(flat_record(item))
        self.assertFalse(flat_record(dict(item,**{'if':{'properties':{'id':{'const':'x'}}}})))
        item['properties']['nested']={'type':'array'};self.assertFalse(flat_record(item))
