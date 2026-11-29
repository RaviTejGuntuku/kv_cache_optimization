import unittest
from implementation.tests import test_finite as finite


class ContainsTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile
    enumerate=finite.Pipeline.enumerate
    assert_language=finite.Pipeline.assert_language

    def test_complete_unique_matching_languages(self):
        base={'type':'array','items':{'enum':['a','bb',None]},'uniqueItems':True,'minItems':0,'maxItems':3}
        for predicate,minimum,maximum in [({'type':'string','minLength':2},1,1),
                                         ({'enum':['a','bb']},0,1),(True,2,2),(False,0,0)]:
            schema=dict(base,contains=predicate,minContains=minimum,maxContains=maximum)
            self.assert_language(schema,[1,2,5,6,8,10,12,15,20])

    def test_default_minimum_capacity_and_invalid_assertions(self):
        base={'type':'array','items':{'enum':['a','b']},'uniqueItems':True}
        for schema in [dict(base,contains={'const':'x'}),dict(base,contains={'const':'a'},minContains=2),
                       dict(base,contains=True,minContains=2,maxContains=1),
                       dict(base,items=False,contains=True)]:
            self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        self.assertEqual(self.compile(dict(base,items=False,contains=True,minContains=0))['status'],'compiled')
        for schema in [dict(base,minContains=-1),dict(base,contains={'enum':['x'],'minLength':-1})]:
            self.assertEqual(self.compile(schema)['code'],'INVALID_SCHEMA')
        self.assertEqual(self.compile(dict(base,uniqueItems=False,contains=True))['status'],'compiled')

    def test_nonunique_matching_preserves_all_counts_orders_and_repetitions(self):
        base={'type':'array','items':{'enum':['a','long',None]},'minItems':0,'maxItems':3}
        for predicate,low,high in [({'const':'long'},1,2),({'type':'string'},0,1),(True,1,2),(False,0,0)]:
            self.assert_language(dict(base,contains=predicate,minContains=low,maxContains=high),[1,2,5,6,7,9,12,15,20,30])

    def test_nonunique_capacity_and_unbounded_length(self):
        base={'type':'array','items':{'enum':['a','long']},'contains':{'const':'long'},'minContains':2}
        result=self.compile(base,19)
        self.assertEqual(result['status'],'compiled',result)
        from implementation.tests.test_finite import RUNTIME
        decision=self.call(RUNTIME,result['artifact'],[])
        self.assertEqual((decision['min_count'],decision['max_count']),(2,3))
        for schema in [dict(base,contains=False),dict(base,maxItems=1),dict(base,maxContains=1)]:
            self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_constant_predicates_with_nonfinite_items(self):
        from implementation.probe_generation import probe
        from implementation.schema_validation import validator_for
        import itertools
        for predicate in [True,False,{}, {'description':'Any item'}]:
            for minimum,maximum in [(0,0),(0,2),(1,2),(2,2)]:
                schema={'type':'array','items':{'type':'string'},'contains':predicate,
                        'minContains':minimum,'maxContains':maximum,'maxItems':3}
                compiled=self.compile(schema,100)
                expected=[list(xs) for n in range(4) for xs in itertools.product(['','x'],repeat=n)
                          if validator_for(schema).is_valid(list(xs))]
                if not expected:
                    self.assertEqual(compiled['code'],'UNSATISFIABLE_SCHEMA');continue
                self.assertEqual(compiled['status'],'compiled',compiled)
                case=dict(id='constant-matches',schema=schema,task='',source='',max_output_bytes=100)
                for n in range(4):
                    value=['x']*n
                    self.assertEqual(probe(case,value)['accepted_value'],value in expected,(schema,value))

    def test_constant_matching_preserves_other_types_and_uniqueness(self):
        from implementation.probe_generation import probe
        cases=[({'contains':False},[None,True,3,'x',{}]),
               ({'type':['array','null'],'contains':False},[None]),
               ({'type':'array','items':{'type':'string'},'uniqueItems':True,
                 'contains':True,'minContains':2,'maxContains':2},[['a','b']]),
               ({'type':'array','prefixItems':[{'type':'string'},{'type':'boolean'}],
                 'items':False,'contains':True,'minContains':2,'maxContains':2},[['x',True]])]
        for schema,values in cases:
            case=dict(id='constant-types',schema=schema,task='',source='',max_output_bytes=100)
            for value in values:self.assertTrue(probe(case,value)['accepted_value'],(schema,value))
        case['schema']=cases[2][0]
        self.assertFalse(probe(case,['a','a'])['accepted_value'])

    def test_constant_matching_budget_and_default_minimum(self):
        schema={'type':'array','items':{'type':'string'},'contains':True}
        self.assertEqual(self.compile(schema,3)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        self.assertEqual(self.compile(schema,4)['status'],'compiled')
        schema['contains']=False
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        schema['minContains']=0
        self.assertEqual(self.compile(schema,2)['status'],'compiled')
