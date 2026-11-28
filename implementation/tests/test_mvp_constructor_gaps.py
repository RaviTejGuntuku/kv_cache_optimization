"""Regression cases from the MVP readiness assessment, with independent oracles."""
import unittest
import copy
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe


class MvpConstructorGaps(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile
    enumerate = finite.Pipeline.enumerate
    assert_language = finite.Pipeline.assert_language

    def independent(self, optional=False, opened=False):
        return {'type':'object',
                'properties':{'a':{'type':'boolean'},'b':{'type':'boolean'},
                              'x':{'enum':['x','long']},'y':{'enum':['y','long']}},
                'required':[] if optional else ['a','b'],
                'additionalProperties':{'type':'boolean'} if opened else False,
                'allOf':[{'if':{'properties':{'a':{'const':True}},'required':['a']},
                          'then':{'required':['x']}},
                         {'if':{'properties':{'b':{'const':True}},'required':['b']},
                          'then':{'required':['y']}}]}

    def test_independent_groups_preserve_every_bounded_assignment(self):
        for optional in [False,True]:
            schema=self.independent(optional=optional)
            self.assert_language(schema,[2,9,19,28,40])

    def test_independent_groups_with_open_remainder_and_guard_absence(self):
        schema=self.independent(optional=True,opened=True)
        del schema['allOf'][0]['if']['required']
        self.check(schema,[{}, {'x':'x'}, {'a':False}, {'a':True},
                           {'a':True,'x':'long','b':True,'y':'y','extra':True},
                           {'a':False,'extra':False}, {'x':'x','extra':'wrong'},
                           {'x':'x','b':True}])

    def test_interacting_groups_are_not_partitioned(self):
        for mutation in ['target','controller','base-count']:
            schema=self.independent()
            if mutation=='target':schema['allOf'][1]['then']={'required':['x']}
            elif mutation=='controller':schema['allOf'][0]['then']={'properties':{'b':{'const':True}}}
            else:schema['maxProperties']=3
            self.assertEqual(self.compile(schema)['status'],'error',mutation)

    def test_partition_artifact_rejects_overlapping_ownership(self):
        artifact=self.compile(self.independent())['artifact']
        self.assertEqual(artifact['plan']['op'],'object_merge')
        broken=copy.deepcopy(artifact)
        broken['plan']['parts'][1]['owned_keys'].append('a')
        self.assertEqual(self.call(finite.RUNTIME,broken,[])['code'],'INVALID_ARTIFACT')
        broken=copy.deepcopy(artifact)
        broken['plan']['parts'][0]['owned_keys']=[]
        self.assertEqual(self.call(finite.RUNTIME,broken,[])['code'],'INVALID_ARTIFACT')

    def test_dead_local_branch_does_not_prune_another_controller(self):
        schema=self.independent()
        schema['properties']['x']=False
        self.check(schema,[{'a':False,'b':False}, {'a':False,'b':True,'y':'y'},
                           {'a':True,'b':False}, {'a':False,'b':True}])

    def test_nested_groups_do_not_create_artificial_fields(self):
        schema={'type':'object','properties':{'container':self.independent()},
                'required':['container'],'additionalProperties':False}
        self.check(schema,[{'container':{'a':False,'b':False}},
                           {'container':{'a':True,'x':'x','b':True,'y':'y'}},
                           {'container':{'a':True,'b':False}}, {}])

    def test_many_independent_controllers_do_not_enumerate_joint_assignments(self):
        schema={'type':'object','properties':{},'required':[],
                'additionalProperties':False,'allOf':[]}
        for i in range(32):
            controller,target=f'c{i}',f'v{i}'
            schema['properties'][controller]={'type':'boolean'}
            schema['properties'][target]={'type':'null'}
            schema['required'].append(controller)
            schema['allOf'].append({'if':{'properties':{controller:{'const':True}}},
                                    'then':{'required':[target]}})
        artifact=self.compile(schema)['artifact']
        import json
        self.assertLess(len(json.dumps(artifact)),100000)
        value=self.call(finite.RUNTIME,artifact,[0,0]*32)['value']
        self.assertTrue(Draft202012Validator(schema).is_valid(value))

    def check(self, schema, values):
        compiled = self.compile(schema, 256)
        self.assertEqual(compiled['status'], 'compiled', compiled)
        for value in values:
            result = probe(dict(id='mvp-gap', schema=schema, task='', source='',
                                max_output_bytes=256), value)
            self.assertEqual(result['accepted_value'], Draft202012Validator(schema).is_valid(value),
                             (value, result))

    def test_conditional_field_exclusion(self):
        schema = {'type':'object', 'additionalProperties':False,
                  'properties':{'kind':{'enum':['application','library']},
                                'i18n':{'type':'boolean'}},
                  'required':['kind'],
                  'if':{'properties':{'kind':{'const':'library'}}},
                  'then':{'not':{'required':['i18n']}}}
        self.assert_language(schema, [20,40,64])
        self.check(schema, [{'kind':'application','i18n':True},
                            {'kind':'library'}, {'kind':'library','i18n':False}])
        schema['then']={'not':{'required':['kind']}}
        self.assertEqual(self.compile(schema)['code'], 'UNSUPPORTED_COMBINATION')

    def test_format_annotation_choices_do_not_restrict_strings(self):
        schema = {'type':'string', 'anyOf':[{'format':'hostname'}, {'format':'ipv4'}]}
        self.check(schema, ['', 'not a hostname!', '127.0.0.1', 42])

    def test_anyof_required_groups_preserve_overlapping_alternatives(self):
        schema = {'type':'object',
                  'properties':{key:{'type':'boolean'} for key in ['a','b','c']},
                  'additionalProperties':False,
                  'anyOf':[{'required':['a','b']}, {'required':['c']}]}
        self.assert_language(schema, [2,10,20,32])
        self.check(schema, [{}, {'a':True}, {'c':False}, {'a':True,'b':False},
                            {'a':True,'b':False,'c':True}, {'c':'wrong'}])
        schema['anyOf'].append({'required':[]})
        self.check(schema, [{}, {'a':True}, {'c':False}, {'c':'wrong'}])

    def test_repeated_branch_properties_preserve_exact_one_presence(self):
        schema = {'type':'object', 'properties':{'a':{'type':'boolean'}, 'b':{'type':'boolean'}},
                  'additionalProperties':False,
                  'oneOf':[{'properties':{'a':{'type':'boolean'}}, 'required':['a']},
                           {'properties':{'b':{'type':'boolean'}}, 'required':['b']}]}
        self.check(schema, [{}, {'a':True}, {'b':False}, {'a':True,'b':False},
                            {'a':'wrong'}, {'b':True,'extra':0}])
        schema['anyOf'] = schema.pop('oneOf')
        self.check(schema, [{}, {'a':True}, {'b':False}, {'a':True,'b':False}, {'a':'wrong'}])

    def test_reference_targets_repeat_without_losing_their_assertions(self):
        schema = {'$defs':{'flag':{'type':'boolean'}}, 'type':'object',
                  'properties':{'a':{'$ref':'#/$defs/flag'},'b':{'$ref':'#/$defs/flag'}},
                  'additionalProperties':False,
                  'oneOf':[{'properties':{'a':{'$ref':'#/$defs/flag'}},'required':['a']},
                           {'properties':{'b':{'$ref':'#/$defs/flag'}},'required':['b']}]}
        self.check(schema, [{}, {'a':True}, {'b':False}, {'a':True,'b':False}, {'a':0}])

    def test_repeated_properties_keep_each_closed_branch_scope(self):
        schema={'type':'object','properties':{'a':{'type':'boolean'},'b':{'type':'boolean'}},
                'oneOf':[{'type':'object','properties':{'a':{'type':'boolean'}},
                          'required':['a'],'additionalProperties':False},
                         {'type':'object','properties':{'b':{'type':'boolean'}},
                          'required':['b'],'additionalProperties':False}]}
        self.check(schema,[{}, {'a':True}, {'b':False}, {'a':True,'b':False},
                           {'a':'wrong'}, {'a':True,'extra':False}])

    def test_tag_intersection_filters_parent_enum_before_disjointness_proof(self):
        schema={'type':'object','properties':{'shape':{'type':'string','enum':['circle','rectangle']},
                                             'radius':{'type':'number'},'width':{'type':'number'}},
                'required':['shape'],
                'oneOf':[{'properties':{'shape':{'enum':['circle']}},'required':['radius']},
                         {'properties':{'shape':{'enum':['rectangle']}},'required':['width']}]}
        self.check(schema,[{'shape':'circle','radius':1}, {'shape':'rectangle','width':2},
                           {'shape':'circle','radius':1,'width':2},
                           {'shape':'circle','width':2}, {'shape':'triangle','radius':1},
                           {'radius':1}, {'shape':'rectangle','width':'wrong'}])

    def test_conditional_not_empty_schema_means_forbidden_field(self):
        schema={'type':'object', 'additionalProperties':False,
                'properties':{'kind':{'enum':['night','day']},
                              'wind':{'type':'boolean'}, 'light':{'type':'boolean'}},
                'required':['kind'],
                'if':{'properties':{'kind':{'const':'night'}}},
                'then':{'required':['light'], 'properties':{'wind':{'not':{}}}},
                'else':{'required':['wind'], 'properties':{'light':{'not':{}}}}}
        self.assert_language(schema, [16,32,64])
        self.check(schema,[{'kind':'night','light':True}, {'kind':'day','wind':False},
                           {'kind':'night','light':True,'wind':False}, {'kind':'night'}])

    def test_root_and_wrapped_independent_conditionals(self):
        schema=self.independent(optional=True)
        root=schema['allOf'].pop(0)
        schema.update(root)
        schema['else']={'not':{'required':['x']}}
        self.assert_language(schema,[2,12,24,40])
        schema={'type':'object','properties':{'a':{'type':'boolean'},'x':{'type':'boolean'}},
                'additionalProperties':False,'allOf':[root]}
        self.assert_language(schema,[2,12,24,40])

    def test_http_2020_dialect_alias_preserves_source_and_runtime_language(self):
        for suffix in ['', '#']:
            schema = {'$schema':'http://json-schema.org/draft/2020-12/schema'+suffix,
                      'type':'object', 'properties':{'x':{'type':'boolean'}},
                      'required':['x'], 'additionalProperties':False}
            self.check(schema, [{'x':True}, {'x':False}, {}, {'x':1}])
            self.assertEqual(self.compile(schema)['artifact']['source_schema'], schema)
            schema={'$schema':schema['$schema'], '$defs':{'v':{'type':'boolean'}},
                    '$ref':'#/$defs/v'}
            self.check(schema, [True, False, 1])

    def test_legacy_id_is_annotation_under_modern_semantics(self):
        schema = {'type':'object','id':'#/properties/networks',
                  'patternProperties':{'^[a-zA-Z0-9._-]+$':{'type':'boolean'}},
                  'additionalProperties':False}
        self.check(schema, [{}, {'x':True}, {'x':'wrong'}, {'!':True}])
        schema = {'$defs':{'v':{'const':'yes'}}, '$ref':'#/$defs/v', 'id':{'arbitrary':'metadata'}}
        self.check(schema, ['yes', 'no', None])
