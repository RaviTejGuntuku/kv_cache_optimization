"""Exact whole-record uniqueness with ordinary nested arrays and tuple tails.

These tests establish schema/count assertions and whole-item byte capacity, not
that a later completion-policy max_items caps arrays hidden inside canonical DFAs.
That execution-profile distinction must be resolved before production rollout.
"""
import itertools
import json
from pathlib import Path
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.tests import test_numeric_profile as numeric
from implementation.tests.test_profile_benchmark_reachability import canonical_reference
from implementation.probe_generation import probe


class CanonicalArrayRecords(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = numeric.NumericProfileTests.compile
    profile = numeric.NumericProfileTests.profile

    def schema(self, history):
        return {'type':'array','uniqueItems':True,'minItems':2,'maxItems':2,
                'items':{'type':'object','additionalProperties':False,
                         'properties':{'tag':{'const':'same'},'history':history},
                         'required':['tag']}}

    def test_every_small_record_pair_matches_value_uniqueness_and_budget(self):
        history={'type':'array','items':{'type':'boolean'},'maxItems':2}
        schema=self.schema(history)
        values=[{'tag':'same'}]+[{'tag':'same','history':list(v)}
            for n in range(3) for v in itertools.product([False,True],repeat=n)]
        oracle=Draft202012Validator(schema)
        for budget in [35,70,110]:
            compiled=self.compile(schema,budget)
            feasible=any(oracle.is_valid([a,b]) and len(canonical_reference([a,b]).encode())<=budget
                         for a,b in itertools.product(values,repeat=2))
            if not feasible:
                self.assertEqual(compiled['code'],'NO_INSTANCE_WITHIN_LIMITS',compiled)
                continue
            self.assertEqual(compiled['status'],'compiled',compiled)
            for a,b in itertools.product(values,repeat=2):
                wires=[canonical_reference(a),canonical_reference(b)]
                actual=self.call(finite.RUNTIME,compiled['artifact'],wires)
                expected=oracle.is_valid([a,b]) and len(('['+','.join(wires)+']').encode())<=budget
                self.assertEqual(actual['status']=='success',expected,(budget,a,b,actual))

    def test_array_order_missing_and_empty_are_distinct(self):
        schema=self.schema({'type':'array','items':{'type':'boolean'}})
        artifact=self.compile(schema,120)['artifact']
        pairs=[({'tag':'same'},{'tag':'same','history':[]}),
               ({'tag':'same','history':[False,True]},{'tag':'same','history':[True,False]}),
               ({'tag':'same','history':[False]},{'tag':'same','history':[False,False]})]
        for pair in pairs:
            result=self.call(finite.RUNTIME,artifact,[canonical_reference(v) for v in pair])
            self.assertEqual(result['status'],'success',result)
        value={'tag':'same','history':[False,True]}
        duplicate=self.call(finite.RUNTIME,artifact,[canonical_reference(value)]*2)
        self.assertEqual(duplicate['code'],'MODEL_OUTPUT_INVALID')
        alias=self.call(finite.RUNTIME,artifact,[canonical_reference(value),json.dumps(value,separators=(',',':'))])
        self.assertEqual(alias['code'],'MODEL_OUTPUT_INVALID')
        self.assertLess(len(artifact['plan']['item']['transitions']),200)

    def test_tuple_prefix_tail_and_minimum_have_exact_language(self):
        history={'type':'array','prefixItems':[{'const':'start'},{'type':'boolean'}],
                 'items':{'enum':[1,2]},'minItems':1,'maxItems':3}
        schema=self.schema(history)
        artifact=self.compile(schema,200)['artifact']
        candidates=[[],['start'],['wrong'],['start',False],['start',True],
                    ['start',True,1],['start',False,2],['start',False,False],
                    ['start',True,1,2]]
        fixed={'tag':'same'}
        oracle=Draft202012Validator(schema)
        for array in candidates:
            value={'tag':'same','history':array}
            result=self.call(finite.RUNTIME,artifact,[canonical_reference(fixed),canonical_reference(value)])
            self.assertEqual(result['status']=='success',oracle.is_valid([fixed,value]),(array,result))

    def test_empty_items_and_finite_capacity_exhaustion(self):
        schema=self.schema({'type':'array','items':False})
        artifact=self.compile(schema,100)['artifact']
        values=[{'tag':'same'},{'tag':'same','history':[]}]
        result=self.call(finite.RUNTIME,artifact,[canonical_reference(v) for v in values])
        self.assertEqual(result['status'],'success',result)
        schema['minItems']=schema['maxItems']=3
        self.assertEqual(self.compile(schema,200)['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_numeric_aliases_and_unsupported_nested_uniqueness(self):
        schema=self.schema({'type':'array','items':{'type':'number','minimum':1,'maximum':2},
                            'minItems':1,'maxItems':1})
        artifact=self.compile(schema,100)['artifact']
        one='{"history":[1],"tag":"same"}'
        two='{"history":[2],"tag":"same"}'
        self.assertEqual(self.call(finite.RUNTIME,artifact,[one,two])['status'],'success')
        for duplicate in [one,'{"history":[1.0],"tag":"same"}']:
            self.assertEqual(self.call(finite.RUNTIME,artifact,[one,duplicate])['code'],
                             'MODEL_OUTPUT_INVALID')
        nested=self.schema({'type':'array','items':{'type':'boolean'},'uniqueItems':True})
        result=self.compile(nested,100)
        self.assertEqual(result['code'],'CONSTRUCTION_UNAVAILABLE',result)

    def test_original_t20_compiles_without_altering_array_constraints(self):
        manifest=json.loads((Path(__file__).resolve().parents[2]/
            'experiments/specs/targeted_semantic60/tasks.json').read_text())
        task=next(t for t in manifest['tasks'] if t['id']=='T20')
        # This isolates canonical-array construction. Production-profile linking
        # and model extraction remain separate required acceptance checks.
        compiled=self.compile(task['schema'],8192,
            profile={'significant_digits':4,'min_order':-3,'max_order':3})
        self.assertEqual(compiled['status'],'compiled',compiled)
        self.assertTrue(Draft202012Validator(task['schema']).is_valid(task['reference']))
        case=dict(id='T20-canonical-regression',schema=task['schema'],task='',source='',
                  max_output_bytes=8192,numeric_profile={
                      'significant_digits':4,'min_order':-3,'max_order':3})
        result=probe(case,task['reference'])
        self.assertTrue(result['accepted_value'],result)


if __name__=='__main__':unittest.main()
