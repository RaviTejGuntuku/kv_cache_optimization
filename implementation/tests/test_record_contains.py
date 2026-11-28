"""Required-field matching partitions preserve object values and byte bounds."""
import itertools
import json
import unittest
from implementation.tests import test_finite as finite
from implementation.tests import test_partitioned_arrays as partition_tests
from implementation.live_pilot import execute
from implementation.probe_generation import steer
from implementation.run_semantic_tasks import exact_json


def schema():
    return {'type':'array','items':{'type':'object','properties':{
        'kind':{'type':'string'},'text':{'type':'string'}},
        'required':['kind','text'],'additionalProperties':False},
        'contains':{'properties':{'kind':{'enum':['primary','fallback']}}},
        'minContains':1,'maxContains':1,'maxItems':2}

class RecordContains(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile
    check=partition_tests.PartitionedArrays.check

    def test_all_small_orders_counts_and_payloads(self):
        s=schema()
        items=[{'kind':kind,'text':text} for kind in ['primary','fallback','other'] for text in ['','x']]
        values=[list(xs) for n in range(3) for xs in itertools.product(items,repeat=n)]
        for budget in [30,60,100]:self.check(s,values,budget)

    def test_empty_partitions_and_vacuous_guard(self):
        s=schema();s['items']['properties']['kind']={'type':'string','pattern':'^other$'}
        self.assertEqual(self.compile(s)['code'],'UNSATISFIABLE_SCHEMA')
        s['minContains']=0
        self.check(s,[[],[{'kind':'other','text':'x'}],[{'kind':'primary','text':'x'}]])
        s=schema();s['items']['properties']['kind']={'enum':['primary','fallback']}
        self.check(s,[[{'kind':'primary','text':''}],[{'kind':'primary','text':''}]*2,[]])
        s['contains']['required']=['kind']
        self.check(s,[[{'kind':'fallback','text':''}],[]])

    def test_required_undeclared_field_and_additional_values(self):
        s={'type':'array','items':{'type':'object','properties':{'text':{'type':'string'}},
             'required':['kind'],'additionalProperties':{'type':'string'}},
           'contains':{'properties':{'kind':{'const':'primary'}}},'maxContains':1,'maxItems':2}
        self.check(s,[[{'kind':'primary','extra':'kept'}],
                      [{'kind':'other','text':'x'},{'kind':'primary'}],
                      [{'kind':'other'}],[{'kind':'primary'},{'kind':'primary'}]])

    def test_boundaries_are_explicit(self):
        s=schema();s['items']['required']=['text']
        # Absence satisfies properties-only guards and consumes one match.
        self.check(s, [[{'text':'x'}], [{'text':'x'}, {'kind':'other','text':''}],
                       [{'text':'x'}, {'kind':'primary','text':''}],
                       [{'kind':'other','text':''}], []])
        s['contains']['required']=['kind']
        # With required, absence is a nonmatch instead.
        self.check(s, [[{'text':'x'}], [{'text':'x'}, {'kind':'primary','text':''}],
                       [{'kind':'other','text':''}], []])
        s=schema();s['contains']['properties']['text']={'const':'x'}
        self.assertEqual(self.compile(s)['code'],'CONSTRUCTION_UNAVAILABLE')

    def test_unique_matching_records_preserve_payload_alternatives(self):
        s=schema();s['uniqueItems']=True;s['maxItems']=3
        primary={'kind':'primary','text':''}
        other={'kind':'other','text':''}
        another={'kind':'other','text':'x'}
        self.check(s,[[primary],[primary,other],[other,primary],
                      [primary,other,another],[primary,other,other],[other,another]],100)

    def test_prompt_identifies_the_field_and_native_answers_are_checked(self):
        s=schema();value=[{'kind':'primary','text':'hello'},{'kind':'other','text':'world'}]
        case=dict(id='record-contains',schema=s,task='Create a primary record and another record.',source='',max_output_bytes=100)
        def provider(packet,decision):
            if decision.get('role') in ['contains_count','contains_partition']:
                self.assertEqual(packet['domain_restrictions'][0]['matching_field'],'kind')
                self.assertIn('field',packet['domain_restrictions'][0]['instruction'])
            return {'wire':exact_json(steer(value,decision))}
        report=execute(case,provider)
        self.assertEqual(report['result']['status'],'success',report['result'])
        self.assertEqual(report['result']['value'],value)
        def wrong(packet,decision):
            answer=steer(value,decision)
            if decision['path']=='/0/kind':answer='other'
            return {'wire':exact_json(answer)}
        self.assertEqual(execute(case,wrong)['result']['code'],'MODEL_OUTPUT_INVALID')
        def violates_nonmatching_partition(packet,decision):
            answer=steer(value,decision)
            if decision['path']=='/1/kind':answer='primary'
            return {'wire':exact_json(answer)}
        self.assertEqual(execute(case,violates_nonmatching_partition)['result']['code'],'MODEL_OUTPUT_INVALID')
