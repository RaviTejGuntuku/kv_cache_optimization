"""Pattern dictionaries: exact key languages, scoped uniqueness and byte budgets."""
import json
import unittest
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class PatternDictionaryTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def schema(self,patterns):
        return dict(type='object',patternProperties=patterns,additionalProperties=False)

    def test_finite_key_exhaustion_and_invalid_keys(self):
        schema=self.schema({'^[ab]$':{'const':'v'}})
        artifact=self.compile(schema,100)['artifact']
        result=self.call(finite.RUNTIME,artifact,[1,'"a"',1,'"b"'])
        self.assertEqual(result['value'],{'a':'v','b':'v'})
        # No unnecessary stop decision after the finite key domain is exhausted.
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'"b"',1,'"a"'])['value'],{'b':'v','a':'v'})
        for answers in [[1,'"c"'],[1,'"a"',1,'"a"'],[1,'"\\u0061"']]:
            self.assertEqual(self.call(finite.RUNTIME,artifact,answers)['code'],'MODEL_OUTPUT_INVALID')

    def test_exact_budget_and_disjoint_patterns(self):
        schema=self.schema({'^a$':{'const':'v'},'^b$':{'const':True}})
        # At 9 bytes only the a/v pair is affordable; the domain choice is deterministic.
        artifact=self.compile(schema,9)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'"a"'])['value'],{'a':'v'})
        artifact=self.compile(schema,100)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,1,'"b"',1,'"a"'])['value'],{'b':True,'a':'v'})
        artifact=self.compile(schema,8)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['value'],{})

    def test_overlap_is_rejected_even_when_one_value_domain_is_false(self):
        for first in [False,{'type':'string'}]:
            result=self.compile(self.schema({'^a+$':first,'^[ab]+$':{'type':'string'}}))
            self.assertEqual(result['code'],'UNSUPPORTED_COMBINATION')
        artifact=self.compile(self.schema({'^a+$':False}))['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['value'],{})

    def test_cyclic_keys_and_typed_values(self):
        schema=self.schema({'^A[0-9]+$':{'type':'string'}})
        case=dict(id='dictionary',schema=schema,task='',source='',max_output_bytes=100)
        self.assertTrue(probe(case,{'A1':'one','A234':'two'})['accepted_value'])
        self.assertFalse(probe(case,{'B1':'one'})['accepted_value'])
        self.assertFalse(probe(case,{'A1':3})['accepted_value'])

    def test_named_and_required_keys_share_the_exact_domains(self):
        from jsonschema import Draft202012Validator
        schema=dict(type='object',properties={'name':{'type':'string'}},
                    patternProperties={'^x_':{'type':'boolean'}},additionalProperties={'type':'null'},
                    required=['name','x_a','other'])
        good={'name':'v','x_a':True,'other':None}
        values=[good,dict(good,x_b=False),dict(good,extra=None),dict(good,x_a='wrong'),
                dict(good,other=3),dict(good,name=False)]
        values += [{k:v for k,v in good.items() if k!=missing} for missing in good]
        for value in values:
            result=probe(dict(id='mixed-patterns',schema=schema,task='',source='',max_output_bytes=100),value)
            self.assertEqual(result['accepted_value'],Draft202012Validator(schema).is_valid(value),(value,result))
        overlap=dict(schema,properties={'x_a':{'type':'boolean'}})
        self.assertEqual(self.compile(overlap)['code'],'UNSUPPORTED_COMBINATION')

    def test_required_key_budget_reservation_and_artifact_validation(self):
        import copy
        schema=dict(type='object',patternProperties={'^[ab]$':{'type':'string','minLength':1}},
                    required=['a','b'],additionalProperties=False)
        self.assertEqual(self.compile(schema,16)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        artifact=self.compile(schema,17)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,['x','y'])['value'],{'a':'x','b':'y'})
        self.assertEqual(self.call(finite.RUNTIME,artifact,['xx'])['code'],'MODEL_OUTPUT_INVALID')
        for change in ['duplicate','bad_domain']:
            bad=copy.deepcopy(artifact)
            if change=='duplicate':bad['plan']['required_keys'].append(bad['plan']['required_keys'][0])
            else:bad['plan']['required_keys'][0]['domain']=999
            self.assertEqual(self.call(finite.RUNTIME,bad,[])['code'],'INVALID_ARTIFACT')
        forbidden=dict(schema,required=['c'])
        self.assertEqual(self.compile(forbidden)['code'],'UNSATISFIABLE_SCHEMA')

    def test_required_key_profile_failure_is_not_unsatisfiability(self):
        from implementation.run_semantic_tasks import compile_schema
        schema=dict(type='object',patternProperties={'^a$':{'enum':[1000]}},
                    required=['a'],additionalProperties=False)
        path=self.path/'limited.json';path.write_text(json.dumps(schema))
        result=compile_schema(path,100,dict(significant_digits=1,min_order=0,max_order=0))
        self.assertEqual(result['code'],'NO_INSTANCE_WITHIN_LIMITS')

    def test_additional_keys_use_the_complement_of_all_patterns(self):
        from jsonschema import Draft202012Validator
        schemas=[dict(type='object',patternProperties={'^x_':{'type':'string'}},
                      additionalProperties={'type':'boolean'}),
                 dict(type='object',patternProperties={'^x_':False},additionalProperties=True),
                 dict(type='object',patternProperties={'^x_':{'type':'string'}})]
        for schema in schemas:
            self.assertEqual(self.compile(schema)['status'],'compiled')
            for value in [{},{'x_a':'a'},{'other':True},{'x_a':'a','other':False},
                          {'x_a':True},{'other':'a'},{'':False},{'é':True},{'a/b':False}]:
                result=probe(dict(id='open-patterns',schema=schema,task='',source='',max_output_bytes=100),value)
                self.assertEqual(result['accepted_value'],Draft202012Validator(schema).is_valid(value),(schema,value,result))

    def test_impossible_patterns_cannot_be_bypassed_by_extra_keys(self):
        schema=dict(type='object',patternProperties={'':False},additionalProperties=True)
        artifact=self.compile(schema)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['value'],{})

    def test_extra_key_prompt_preserves_excluded_patterns(self):
        from implementation.live_pilot import execute
        from implementation.probe_generation import steer
        from implementation.run_semantic_tasks import exact_json
        schema=dict(type='object',patternProperties={'^x_':{'type':'string'}},
                    additionalProperties={'type':'boolean'})
        target={'other':True};seen=[]
        def provider(packet,decision):
            if decision.get('role')=='additional_field_key':seen.append(decision['schema_constraints'])
            return {'wire':exact_json(steer(target,decision))}
        result=execute(dict(id='extra-key-context',schema=schema,task='',source='',max_output_bytes=100),provider)
        self.assertEqual(result['result']['value'],target)
        self.assertEqual(seen,[{'type':'string','not':{'anyOf':[{'pattern':'^x_'}]}}])

    def test_all_small_dictionary_values_and_orders_remain_reachable(self):
        import itertools
        schema=self.schema({'^[ab]$':{'type':'boolean'}})
        values=[{}]
        for count in [1,2]:
            for keys in itertools.permutations(['a','b'],count):
                values.extend(dict(zip(keys,items)) for items in itertools.product([False,True],repeat=count))
        for budget in [2,9,10,18,19,20]:
            for value in values:
                case=dict(id='dictionary-exhaustive',schema=schema,task='',source='',max_output_bytes=budget)
                expected=len(json.dumps(value,separators=(',',':')).encode())<=budget
                self.assertEqual(probe(case,value)['accepted_value'],expected,(budget,value))

    def test_selected_value_subschema_reaches_the_prompt(self):
        from implementation.live_pilot import execute
        from implementation.probe_generation import steer
        from implementation.run_semantic_tasks import exact_json
        schema=self.schema({'^A[0-9]+$':{'type':'object','additionalProperties':False,
            'properties':{'reason':{'type':'string','description':'Explain the check exemption.'}},'required':['reason']}})
        target={'A1':{'reason':'Legacy component'}};seen=[]
        def provider(packet,decision):
            if decision['path']=='/A1/reason':seen.append(packet['schema_constraints']['local'])
            return dict(wire=exact_json(steer(target,decision)))
        report=execute(dict(id='dictionary-context',schema=schema,task='',source='',max_output_bytes=100),provider)
        self.assertEqual(report['result']['value'],target)
        self.assertEqual(seen,[schema['patternProperties']['^A[0-9]+$']['properties']['reason']])
