"""Combined uniqueness/matching: all small values, orders and byte budgets."""
import copy
import itertools
import unittest
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric
from implementation.probe_generation import probe
from implementation.schema_validation import validator_for


class DistinctMatchingTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_all_small_arrays_and_budgets(self):
        values=[list(xs) for n in range(4) for xs in itertools.product(['a','bb','ccc'],repeat=n)]
        for low,high in [(0,0),(0,1),(1,1),(1,2),(2,2)]:
            schema={'type':'array','items':{'type':'string','pattern':'^(a|bb|ccc)$'},
                    'uniqueItems':True,'contains':{'pattern':'^[ab]'},'minContains':low,'maxContains':high,'maxItems':3}
            oracle=validator_for(schema)
            for budget in [2,9,11,16]:
                case=dict(id='distinct-matching',schema=schema,task='',source='',max_output_bytes=budget)
                for value in values:
                    expected=oracle.is_valid(value) and len(finite.canonical(value).encode())<=budget
                    self.assertEqual(probe(case,value)['accepted_value'],expected,(schema,budget,value))

    def test_capacity_empty_partitions_and_tight_reservation(self):
        base={'type':'array','items':{'type':'string','pattern':'^(a|bb|ccc|d+)$'},'uniqueItems':True,
              'contains':{'const':'a'},'minContains':1,'maxContains':1,'minItems':2,'maxItems':3}
        for budget,value,valid in [(9,['a','d'],True),(9,['d','a'],True),(9,['a','bb'],False),
                                  (10,['a','bb'],True),(10,['a','dd'],True),(14,['d','a','bb'],True),
                                  (14,['a','d','d'],False),(14,['a','bb','ccc'],False)]:
            case=dict(id='reserved',schema=base,task='',source='',max_output_bytes=budget)
            self.assertEqual(probe(case,value)['accepted_value'],valid,(budget,value))
        self.assertEqual(self.compile(dict(base,minContains=2,maxContains=2),40)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile(dict(base,contains={'const':'missing'},minContains=0),40)['status'],'compiled')

    def test_numeric_partition_semantics(self):
        schema={'type':'array','items':{'type':'integer','minimum':0,'maximum':3},'uniqueItems':True,
                'contains':{'minimum':2},'minItems':2,'maxItems':3,'minContains':1,'maxContains':1}
        case=dict(id='numeric-unique-matches',schema=schema,task='',source='',max_output_bytes=40,
                  numeric_profile=numeric.NumericProfileTests.profile)
        for value,valid in [([0,2],True),([3,1,0],True),([2,3],False),([0,0,2],False),([0,1],False)]:
            self.assertEqual(probe(case,value)['accepted_value'],valid,value)

    def test_forged_overlap_cost_and_capacity_rejected(self):
        schema={'type':'array','items':{'type':'string','pattern':'^[ab]$'},'uniqueItems':True,
                'contains':{'const':'a'},'minItems':2,'maxItems':2}
        result=self.compile(schema,20);self.assertEqual(result['status'],'compiled')
        artifact=result['artifact'];self.assertEqual(artifact['plan']['op'],'distinct_matching_array')
        for mutation in ['overlap','cost','capacity']:
            bad=copy.deepcopy(artifact);plan=bad['plan']
            if mutation=='overlap':plan['other_domain']=copy.deepcopy(plan['matching_domain'])
            elif mutation=='cost':plan['cost_by_count'][2]+=1
            else:plan['matching_domain']['capacity_by_length'][3]+=1
            self.assertEqual(self.call(finite.RUNTIME,bad,[])['code'],'INVALID_ARTIFACT',mutation)

    def test_selected_predicate_and_duplicate_mask_handoff(self):
        schema={'type':'array','items':{'type':'string','pattern':'^[abc]$'},'uniqueItems':True,
                'contains':{'const':'a'},'minItems':3,'maxItems':3,'minContains':1,'maxContains':1}
        artifact=self.compile(schema,30)['artifact']
        decision=self.call(finite.RUNTIME,artifact,[1])
        self.assertEqual(decision['selected_contains_constraint'],{'const':'a'})
        decision=self.call(finite.RUNTIME,artifact,[1,'"a"','"b"'])
        self.assertEqual(decision['excluded_wires'],['"b"'])
        self.assertEqual(decision['selected_contains_constraint'],{'not':{'const':'a'}})
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'"a"','"b"','"b"'])['code'],'MODEL_OUTPUT_INVALID')
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'"a"','"b"','"c"'])['value'],['a','b','c'])

    def test_unique_records_compare_whole_values_and_keep_field_predicate(self):
        schema={'type':'array','items':{'type':'object','properties':{
                    'tag':{'type':'string','pattern':'^[ab]$'},'payload':{'type':'boolean'}},
                    'required':['tag','payload'],'additionalProperties':False},'uniqueItems':True,
                'contains':{'properties':{'tag':{'const':'a'}},'required':['tag']},
                'minContains':1,'maxContains':2,'minItems':3,'maxItems':3}
        domain=[{'tag':tag,'payload':flag} for tag in ['a','b'] for flag in [False,True]]
        case=dict(id='distinct-record-matches',schema=schema,task='',source='',max_output_bytes=200)
        for values in itertools.permutations(domain,3):
            self.assertTrue(probe(case,list(values))['accepted_value'],values)
        self.assertFalse(probe(case,[domain[0],domain[0],domain[2]])['accepted_value'])
        decision=self.call(finite.RUNTIME,self.compile(schema,200)['artifact'],[0,1])
        self.assertEqual(decision['selected_contains_constraint'],schema['contains'])

    def test_native_mask_handoff_uses_partition_and_exclusions(self):
        import json
        from implementation.live_pilot import execute
        from implementation.mask_client import MaskClient
        schema={'type':'array','items':{'type':'string','pattern':'^[abc]$'},'uniqueItems':True,
                'contains':{'const':'a'},'minItems':3,'maxItems':3,'minContains':1,'maxContains':1}
        case=dict(id='masked-unique-match',schema=schema,task='Choose three distinct letters including a.',
                  source='',max_output_bytes=13)
        path=self.path/'mask-vocab.json';path.write_text(json.dumps(dict(vocabulary=['"a"','"b"','"c"','EOS'],eos_id=3)))
        exclusions=[]
        with MaskClient(path) as client:
            def provider(packet,decision):
                if decision['kind']=='CHOICE':return dict(wire='0')
                identity=str(len(exclusions));exclusions.append(decision['excluded_wires'])
                client.command(op='compile',id='domain'+identity,spec=dict(kind='dfa',byte_dfa=decision['byte_dfa'],max_value_bytes=decision['domain_max_bytes']))
                state=client.command(op='start',id=identity,domain='domain'+identity,max_tokens=2,
                    max_value_bytes=decision['max_value_bytes'],excluded_wires=decision['excluded_wires'])
                while state['status']=='pending':
                    self.assertTrue(state['allowed'])
                    state=client.command(op='accept',id=identity,token=min(state['allowed']),position=state['position'],generation=state['generation'])
                self.assertEqual(state['status'],'complete')
                return dict(wire=state['wire'])
            result=execute(case,provider)
        self.assertEqual(result['result']['value'],['b','c','a'])
        self.assertTrue(result['schema_valid'])
        self.assertEqual(exclusions,[[],['"b"'],[]])
