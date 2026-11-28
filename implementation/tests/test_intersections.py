"""Deterministic conjunctions preserve each assertion's original scope."""
import itertools
import unittest
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.schema_validation import validator_for
from implementation.run_semantic_tasks import compile_schema, exact_json


class Intersections(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check_candidates(self,schema,candidates,budget=100,profile=None):
        validator=validator_for(schema)
        case=dict(id='deterministic-intersection',schema=schema,task='',source='',max_output_bytes=budget)
        if profile is not None:case['numeric_profile']=profile
        path=self.path/'schema.json';path.write_text(exact_json(schema))
        compiled=compile_schema(path,budget,profile)
        self.assertEqual(compiled['status'],'compiled',compiled)
        for candidate in candidates:
            expected=validator.is_valid(candidate) and len(finite.canonical(candidate).encode())<=budget
            self.assertEqual(probe(case,candidate)['accepted_value'],expected,candidate)

    def test_numeric_intervals_and_multiple_intersection(self):
        schema={'allOf':[{'type':'number','minimum':0,'multipleOf':0.2},
                         {'maximum':2,'multipleOf':0.3},{'exclusiveMinimum':0.5}]}
        self.check_candidates(schema,[0,0.2,0.3,0.6,1.2,1.8,2,2.4,'0.6',None],
                              profile=dict(significant_digits=4,min_order=-3,max_order=3))
        schema={'allOf':[{'type':['number','string']},{'type':'integer','minimum':1,'maximum':3}]}
        self.check_candidates(schema,[0,1,1.5,2,3,4,'x',True])
        for schema in [{'allOf':[{'type':'string'},{'type':'number'}]},
                       {'allOf':[{'type':'integer','minimum':2},{'exclusiveMaximum':2}]}]:
            self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_object_closure_is_not_flattened(self):
        schema={'allOf':[
            {'type':'object','properties':{'a':{'enum':[0,1]},'b':{'enum':['x','y']}},'additionalProperties':False},
            {'properties':{'a':{'const':1}},'required':['a'],'additionalProperties':{'type':'string'}}]}
        candidates=[{}, {'a':0}, {'a':1}, {'a':1,'b':'x'}, {'a':1,'b':'y'},
                    {'a':1,'b':0}, {'a':1,'extra':'x'}, {'b':'x'},None]
        self.check_candidates(schema,candidates)
        schema={'allOf':[{'type':'object','properties':{'a':{'type':'string'}},'required':['a']},
                         {'additionalProperties':False}]}
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

        schema={'allOf':[
            {'type':'object','properties':{'a':{'enum':[0,1]}},'additionalProperties':False},
            {'properties':{'b':{'enum':['x','y']}},'additionalProperties':False}]}
        self.check_candidates(schema,[{}, {'a':0}, {'b':'x'}, {'a':0,'b':'x'}])

    def test_tuple_item_scopes_and_length_bounds(self):
        schema={'allOf':[
            {'type':'array','prefixItems':[{'enum':[0,1]}],'items':{'enum':['x','y']}},
            {'prefixItems':[{'const':1},{'const':'x'}],'items':False,'minItems':1}]}
        candidates=[list(xs) for n in range(4) for xs in itertools.product([0,1,'x','y'],repeat=n)]
        self.check_candidates(schema,candidates)
        schema={'type':'array','allOf':[{'items':{'enum':[0,1]}},{'minItems':2},{'maxItems':3}]}
        candidates=[list(xs) for n in range(5) for xs in itertools.product([0,1],repeat=n)]
        self.check_candidates(schema,candidates)

    def test_contains_orphan_bounds_and_string_intersections(self):
        schema={'allOf':[{'type':'array','items':{'enum':['a','b']},'maxItems':3},
                         {'contains':{'const':'a'}},{'minContains':3,'maxContains':0}]}
        candidates=[list(xs) for n in range(4) for xs in itertools.product(['a','b'],repeat=n)]
        self.check_candidates(schema,candidates)
        schema={'allOf':[{'type':'string','pattern':'^[ab]+$','minLength':1},
                         {'minLength':2,'maxLength':3}]}
        self.check_candidates(schema,['','a','ab','baa','aaaa','abc',None])

    def test_empty_regular_conjunction_is_proved_unsatisfiable(self):
        schema={'allOf':[{'type':'string','pattern':'^a+$'},{'type':'string','pattern':'^b+$'}]}
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        self.assertEqual(self.compile({'allOf':[schema,{'type':'string'}]})['code'],
                         'UNSATISFIABLE_SCHEMA')

    def test_conjunction_only_nesting_and_reference_aliases(self):
        schema={'$defs':{'limits':{'allOf':[{'minItems':2},{'maxItems':3}]}},
                'allOf':[{'type':'array','items':{'enum':[0,1]}},{'$ref':'#/$defs/limits'}]}
        candidates=[list(xs) for n in range(5) for xs in itertools.product([0,1],repeat=n)]
        self.check_candidates(schema,candidates)
        self.check_candidates({'allOf':[{'type':'integer'},
                              {'anyOf':[{'const':0},{'const':1}]}]},[0,1,2,'0',True])
        for child in [
            {'if':{'const':0},'then':{'allOf':[{'const':0}]}},
            {'not':{'allOf':[{'const':0}]}}]:
            self.assertEqual(self.compile({'allOf':[{'type':'integer'},child]})['code'],
                             'UNSUPPORTED_COMBINATION')

    def test_handoff_exposes_enforced_domain_after_normalization(self):
        from implementation.live_pilot import execute
        schema={'allOf':[
            {'type':'object','properties':{'name':{'type':'string','minLength':2}},'required':['name']},
            {'properties':{'name':{'maxLength':3}},'additionalProperties':False}]}
        seen=[]
        def provider(packet,decision):
            seen.append(packet['schema_constraints']['local'])
            return {'wire':'"ab"'}
        report=execute(dict(id='merged-handoff',schema=schema,task='',source='',max_output_bytes=30),provider)
        self.assertEqual(report['result']['value'],{'name':'ab'})
        self.assertEqual(seen,[{'type':'string','minLength':2,'maxLength':3}])
