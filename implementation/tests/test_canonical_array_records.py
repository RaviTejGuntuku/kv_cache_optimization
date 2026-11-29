"""Public policy rejects array-containing unique records without size heuristics."""
import json
from pathlib import Path
import unittest
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric


class CanonicalArrayRecords(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = numeric.NumericProfileTests.compile
    profile = numeric.NumericProfileTests.profile

    def schema(self, history):
        return {'type':'array','uniqueItems':True,'minItems':2,'maxItems':2,
                'items':{'type':'object','additionalProperties':False,
                         'properties':{'tag':{'type':'boolean'},'history':history},
                         'required':['tag']}}

    def test_array_record_domain_rejected_independently_of_size(self):
        for history in [
            {'type':'array','items':False},
            {'type':'array','items':{'type':'boolean'},'maxItems':2},
            {'type':'array','prefixItems':[{'const':'start'}],'items':False},
            {'type':'object','properties':{'nested':{'type':'array','items':{'type':'boolean'}}},
             'additionalProperties':False},
        ]:
            for budget in [100,10000]:
                result=self.compile(self.schema(history),budget)
                self.assertEqual(result['code'],'UNSUPPORTED_COMBINATION',result)
                self.assertIn('containing arrays',result['message'])

    def test_ordinary_arrays_and_scalar_records_still_compile(self):
        schema=self.schema({'type':'array','items':{'type':'boolean'}})
        schema['uniqueItems']=False
        self.assertEqual(self.compile(schema,200)['status'],'compiled')
        schema=self.schema({'type':'boolean'})
        self.assertEqual(self.compile(schema,200)['status'],'compiled')

    def test_original_t20_is_an_explicit_policy_rejection(self):
        tasks=json.loads((Path(__file__).resolve().parents[2]/
            'experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
        schema=next(t['schema'] for t in tasks if t['id']=='T20')
        result=self.compile(schema,8192,profile={'significant_digits':4,'min_order':-3,'max_order':3})
        self.assertEqual(result['code'],'UNSUPPORTED_COMBINATION',result)
        self.assertIn('containing arrays',result['message'])


if __name__=='__main__':unittest.main()
