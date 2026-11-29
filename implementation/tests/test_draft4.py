"""Checked Draft-04 translation against the original dialect oracle."""
import json
import unittest
from jsonschema import Draft4Validator
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.run_semantic_tasks import compile_schema

DRAFT4='http://json-schema.org/draft-04/schema#'

class Draft4Compatibility(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check_candidates(self,schema,candidates):
        Draft4Validator.check_schema(schema)
        self.assertEqual(self.compile(schema)['status'],'compiled')
        for value in candidates:
            result=probe(dict(id='draft4',schema=schema,task='',source='',max_output_bytes=4096),value)
            self.assertEqual(result['accepted_value'],Draft4Validator(schema).is_valid(value),(value,result))

    def test_additional_items_ignored_for_homogeneous_arrays(self):
        schema={'$schema':DRAFT4,'type':'array','items':{'enum':['a','b']},'additionalItems':False,'maxItems':3}
        self.check_candidates(schema,[[],['a'],['a','b'],['a']*3,['a']*4,['c'],None])
        self.check_candidates({'$schema':DRAFT4,'type':'array','additionalItems':False,'maxItems':2},[[],[1],[1,2],[1,2,3]])

    def test_exclusive_bounds_and_reference(self):
        for exclusive in [False,True]:
            schema={'$schema':DRAFT4,'type':'number','enum':[0,1,2], 'minimum':0,'maximum':2,
                    'exclusiveMinimum':exclusive,'exclusiveMaximum':exclusive}
            self.check_candidates(schema,[-1,0,1,2,3,'1',True])
        schema={'$schema':DRAFT4,'definitions':{'x':{'enum':['a','b']}},'$ref':'#/definitions/x'}
        self.check_candidates(schema,['a','b','c',None])

    def test_unsupported_semantics_are_not_reinterpreted(self):
        for fragment in [{'const':1},{'contains':{'type':'string'}},{'id':'nested'},
                         {'type':['integer','string']},
                         {'dependencies':{'x':['y']}},{'$anchor':'x'}]:
            self.assertEqual(self.compile({'$schema':DRAFT4,**fragment})['code'],'UNSUPPORTED_DIALECT',fragment)
        schema={'$schema':DRAFT4,'extra':{'const':1},'type':'object','properties':{'x':{'$ref':'#/extra'}}}
        self.assertEqual(self.compile(schema)['code'],'UNSUPPORTED_DIALECT')
        for fragment in [{'items':True},{'properties':{'x':False}}, {'required':[]},
                         {'exclusiveMinimum':True},{'minimum':0,'exclusiveMinimum':1}]:
            self.assertEqual(self.compile({'$schema':DRAFT4,**fragment})['code'],'INVALID_SCHEMA',fragment)
        # Instance payloads are not schemas.
        self.check_candidates({'$schema':DRAFT4,'enum':[{'const':1,'id':'x'}]},[{'const':1,'id':'x'},{}])

    def test_root_identifier_with_local_pointer_keeps_constraints(self):
        schema={'$schema':DRAFT4,'id':'https://example.org/root.json',
                'definitions':{'name':{'type':'string','enum':['a','b']}},
                'type':'object','properties':{'name':{'$ref':'#/definitions/name'}},
                'required':['name'],'additionalProperties':False}
        self.check_candidates(schema,[{'name':'a'},{'name':'b'},{'name':'c'},{},{'name':'a','extra':1}])
        # A nested identifier changes the resource of local pointers. Do not
        # silently bind its reference to the outer definitions/name.
        nested=dict(schema,properties={'name':{'id':'https://example.org/inner.json',
                                              '$ref':'#/definitions/name'}})
        self.assertEqual(self.compile(nested)['code'],'UNSUPPORTED_DIALECT')
        for identifier in ['#named','relative.json','https://example.org/root.json#named']:
            self.assertEqual(self.compile(dict(schema,id=identifier))['code'],'UNSUPPORTED_DIALECT')
        self.assertEqual(self.compile(dict(schema,id=4))['code'],'INVALID_SCHEMA')

    def test_original_geojson(self):
        manifest=json.loads((finite.ROOT.parent/'docs/development_suite/manifest.json').read_text())
        case=next(c for c in manifest['cases'] if c['case_id']=='D15')
        schema=case['schema']
        path=self.path/'geo.json';path.write_text(json.dumps(schema))
        profile=dict(significant_digits=16,min_order=-12,max_order=12)
        result=compile_schema(path,8192,profile)
        self.assertEqual(result['status'],'compiled',result)
        self.assertEqual(result['artifact']['source_schema'],schema)
        candidates=[{'type':'Point','coordinates':[1,2]},
                    {'type':'Point','coordinates':[1]},
                    {'type':'Point','coordinates':[1,2,3,4]},
                    {'type':'LineString','coordinates':[[1,2],[3,4]]},
                    {'type':'LineString','coordinates':[[1,2]]},
                    {'type':'Polygon','coordinates':[[[0,0],[1,0],[1,1],[0,0]]]},
                    {'type':'Polygon','coordinates':[[[0,0],[1,0],[1,1]]]},
                    {'type':'Bogus','coordinates':[1,2]}, {},
                    {'type':'MultiPoint','coordinates':[[1,2],[3,4]]},
                    {'type':'MultiLineString','coordinates':[[[1,2],[3,4]]]},
                    {'type':'MultiPolygon','coordinates':[[[[0,0],[1,0],[1,1],[0,0]]]]}]
        for value in candidates:
            result=probe(dict(id='D15',schema=schema,task='',source='',max_output_bytes=8192,numeric_profile=profile),value)
            self.assertEqual(result['accepted_value'],Draft4Validator(schema).is_valid(value),(value,result))
