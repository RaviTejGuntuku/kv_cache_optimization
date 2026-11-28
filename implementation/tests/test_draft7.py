"""Checked legacy compatibility, validated against the original Draft-07 schema."""
import json
from pathlib import Path
import unittest
from jsonschema import Draft7Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe

DRAFT7='http://json-schema.org/draft-07/schema#'

class Draft7Compatibility(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_original_t04_reference_and_invalid_key(self):
        manifest=json.loads((finite.ROOT.parent/'docs/benchmark_contract_tasks/tasks.json').read_text())
        task=next(t for t in manifest['tasks'] if t['id']=='T04')
        compiled=self.compile(task['schema'])
        self.assertEqual(compiled['status'],'compiled',compiled)
        self.assertEqual(compiled['artifact']['source_schema'],task['schema'])
        for sample in task['probes']:
            valid=Draft7Validator(task['schema']).is_valid(sample['instance'])
            result=probe(dict(id='T04',schema=task['schema'],task='',source='',max_output_bytes=4096),sample['instance'])
            self.assertEqual(result['accepted_value'],valid,result)

    def test_shared_rules_and_instance_annotations(self):
        payload={'prefixItems':[False],'dependencies':{'x':['y']},'format':'unknown'}
        schema={'$schema':DRAFT7,'const':'value','default':payload,'examples':[{'items':[False]}]}
        artifact=self.compile(schema)['artifact']
        result=self.call(finite.RUNTIME,artifact,[])
        self.assertEqual(result['value'],'value')
        self.assertTrue(Draft7Validator(schema).is_valid(result['value']))
        schema={'$schema':DRAFT7,'type':'array','items':{'enum':['a','b']},'minItems':1,'maxItems':1}
        artifact=self.compile(schema)['artifact']
        for option in [0,1]:
            value=self.call(finite.RUNTIME,artifact,[option])['value']
            self.assertTrue(Draft7Validator(schema).is_valid(value))

    def test_dialect_specific_assertions_are_not_reinterpreted(self):
        for assertion in [dict(prefixItems=[False]),dict(dependentRequired={'x':['y']}),
                          dict(minContains=0),dict(unevaluatedProperties=False)]:
            schema={'$schema':DRAFT7,'type':'object',**assertion}
            self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_DIALECT',schema)

    def test_presence_dependencies_preserve_original_dialect(self):
        import itertools
        for dependency in [['y'], {'required':['y']}, True, {}]:
            schema={'$schema':DRAFT7,'type':'object',
                    'properties':{key:{'const':True} for key in ['x','y','z']},
                    'additionalProperties':False,
                    'dependencies':{'x':dependency,'y':['z']}}
            self.assertEqual(self.compile(schema)['status'],'compiled')
            oracle=Draft7Validator(schema)
            for flags in itertools.product([False,True],repeat=3):
                value={key:True for key,present in zip(['x','y','z'],flags) if present}
                result=probe(dict(id='legacy-dependencies',schema=schema,task='',source='',max_output_bytes=100),value)
                self.assertEqual(result['accepted_value'],oracle.is_valid(value),(dependency,value,result))
        # Do not bypass resolution or compound-constraint checks inside a dependency.
        for dependency in [{'$ref':'#/definitions/rule'}, {'properties':{'y':{'const':True}}},False]:
            schema={'$schema':DRAFT7,'type':'object','definitions':{'rule':{'required':['y']}},
                    'dependencies':{'x':dependency}}
            self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_DIALECT')
        for dependency in [['y','y'], ['y',1], {'required':['y','y']}, 1]:
            self.assertEqual(self.compile({'$schema':DRAFT7,'type':'object',
                                          'dependencies':{'x':dependency}})['code'],'INVALID_SCHEMA')

    def test_ref_siblings_and_hidden_pointer_targets(self):
        schema={'$schema':DRAFT7,'definitions':{'v':{'const':'yes'}},'$ref':'#/definitions/v','const':'no'}
        self.assertTrue(Draft7Validator(schema).is_valid('yes'))
        self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],'yes')
        # A target under an extension container must not bypass dialect checks.
        schema={'$schema':DRAFT7,'extra':{'type':'array','prefixItems':[False]},'properties':{'x':{'$ref':'#/extra'}},'type':'object'}
        self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_DIALECT')
        schema={'$schema':DRAFT7,'type':'object','properties':{'x':{'$schema':'https://json-schema.org/draft/2020-12/schema','const':1}}}
        self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_DIALECT')

    def test_2020_semantics_unchanged(self):
        schema={'$schema':'https://json-schema.org/draft/2020-12/schema','type':'array','items':{'const':'one'},'minItems':1,'maxItems':1}
        value=self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value']
        self.assertEqual(value,['one'])
