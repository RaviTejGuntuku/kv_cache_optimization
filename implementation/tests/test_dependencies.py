"""Positive presence implications preserve the complete feasible object language."""
import unittest
from implementation.tests import test_finite as finite

class DependencyTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile
    enumerate=finite.Pipeline.enumerate
    assert_language=finite.Pipeline.assert_language

    def test_chains_cycles_order_and_budget(self):
        for keys in [('a','b','c'),('c','b','a')]:
            for deps in [{'a':['b'],'b':['c']},{'a':['b'],'b':['a']},{'a':['c'],'b':['c']},{'a':['a']}]:
                schema={'type':'object','additionalProperties':False,
                    'properties':{k:{'enum':['x','long']} for k in keys},'dependentRequired':deps}
                self.assert_language(schema,[2,8,9,10,16,17,20,25,32,40])
                schema['required']=['a']
                self.assert_language(schema,[2,9,17,25,32,40])

    def test_dead_trigger_and_required_dependency(self):
        schema={'type':'object','additionalProperties':False,'properties':{'a':{'const':'x'},'b':False},
                'dependentRequired':{'a':['b']}}
        self.assert_language(schema,[2,20])
        schema['required']=['a']
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')
        schema={'type':'object','additionalProperties':False,'properties':{'a':{'const':'x'}},
                'dependentRequired':{'never':['a']}}
        self.assert_language(schema,[2,9,20])
        schema['dependentRequired']={'a':['missing']}
        self.assert_language(schema,[2,9,20])
        schema['required']=['a']
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_invalid_dependencies_are_explicit(self):
        base={'type':'object','additionalProperties':False,'properties':{'a':{'const':'x'}}}
        for deps in [False,{'a':'b'},{'a':['b','b']},{'a':[1]}]:
            self.assertEqual(self.compile(dict(base,dependentRequired=deps))['code'],'INVALID_SCHEMA')

    def test_open_dependency_names_cannot_escape_through_dynamic_keys(self):
        from implementation.probe_generation import probe
        from jsonschema import Draft202012Validator
        schema={'type':'object','additionalProperties':{'type':'string'},
                'properties':{'fixed':{'type':'boolean'}},
                'dependentRequired':{'a':['b'],'b':['c']}}
        case=dict(id='open-deps',schema=schema,task='',source='',max_output_bytes=100)
        for value in [{},{'a':'x'},{'a':'x','b':'y'}, {'a':'x','b':'y','c':'z'},
                      {'b':'y','c':'z','extra':'v'},{'a':True,'b':'y','c':'z'},
                      {'fixed':True,'extra':'v'},{'fixed':'v'}]:
            self.assertEqual(probe(case,value)['accepted_value'],Draft202012Validator(schema).is_valid(value),value)

    def test_open_required_dependency_inherits_extra_domain(self):
        from implementation.probe_generation import probe
        schema={'type':'object','required':['a'],'properties':{'a':{'const':'x'}},
                'additionalProperties':{'const':'y'},'dependentRequired':{'a':['b']}}
        case=dict(id='required-deps',schema=schema,task='',source='',max_output_bytes=100)
        self.assertTrue(probe(case,{'a':'x','b':'y','other':'y'})['accepted_value'])
        self.assertFalse(probe(case,{'a':'x','b':'x'})['accepted_value'])
        schema['additionalProperties']=False
        self.assertEqual(self.compile(schema)['code'],'UNSATISFIABLE_SCHEMA')

    def test_original_supplemental_d08_nested_open_dependency(self):
        import json
        from implementation.probe_generation import probe
        from jsonschema import Draft202012Validator
        manifest=json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())
        task=next(c for c in manifest['cases'] if c['case_id']=='D08')
        case=dict(id='D08',schema=task['schema'],task='',source='',max_output_bytes=8192)
        for fixture in task['fixtures']:
            self.assertEqual(Draft202012Validator(task['schema']).is_valid(fixture['instance']),fixture['expected_valid'])
            result=probe(case,fixture['instance'])
            self.assertEqual(result['accepted_value'],fixture['expected_valid'],result)
