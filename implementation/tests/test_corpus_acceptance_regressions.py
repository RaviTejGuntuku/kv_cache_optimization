"""Upstream acceptance-review witnesses through current compiler + C++ runtime.

Fixtures steer real runtime decisions; the independent oracle is used only to
label/select test fixtures, never to enforce generation. No compiler source edits.
Selected subschemas retain siblings and original reference definitions. These
are regression witnesses, not exhaustive language-equivalence proofs.
"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from implementation.completion_certificate import certify_artifact
from implementation.probe_generation import steer, equal, canonical_wire, numeric_probe_wire
from implementation.run_semantic_tasks import compile_schema, exact_json
from implementation.runtime_session import RuntimeSession
from implementation.schema_validation import validator_for

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'experiments/specs/schema_preserving_corpus/tasks.jsonl'


class CorpusAcceptanceRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas={}
        for line in MANIFEST.read_text().splitlines():
            row=json.loads(line);cls.schemas[row['id']]=row['schema']
        cls.artifacts={}

    def selected(self,id,pointer=''):
        root=self.schemas[id];node=root
        for part in pointer.split('/')[1:]:
            part=part.replace('~1','/').replace('~0','~')
            node=node[int(part)] if isinstance(node,list) else node[part]
        result=deepcopy(node)
        if pointer:
            for name in ('$defs','definitions'):
                if name in root:result[name]=deepcopy(root[name])
        return result

    def artifact(self,schema):
        key=exact_json(schema)
        if key not in self.artifacts:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'schema.json';path.write_text(key)
                compiled=compile_schema(path,'schema',dict(significant_digits=16,min_order=-12,max_order=12),use_cache=False)
            self.assertEqual(compiled['status'],'compiled',compiled)
            self.assertEqual(compiled.get('compilation_limit_failures',[]),[])
            self.artifacts[key]=certify_artifact(compiled['artifact'])['artifact']
        return self.artifacts[key]

    def reachable(self,schema,candidate,first_choice=None):
        artifact=self.artifact(schema);trace=[]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'artifact.json';path.write_text(exact_json(artifact))
            with RuntimeSession(path) as runtime:
                for _ in range(1000):
                    decision=runtime.receive()
                    if decision['status']!='need_input':
                        return decision.get('status')=='success' and equal(decision['value'],candidate),decision,trace
                    try:
                        answer=first_choice if not trace and first_choice is not None else steer(candidate,decision)
                    except (ValueError,StopIteration,KeyError,TypeError) as error:
                        return False,dict(status='fixture_unreachable',detail=str(error),decision=decision),trace
                    if decision.get('response_codec')=='json_number_text':answer=numeric_probe_wire(answer,decision)
                    elif decision.get('response_codec') in ('json_object_text','json_value_text'):answer=canonical_wire(answer)
                    trace.append(dict(kind=decision['kind'],role=decision.get('role'),path=decision['path'],answer=answer))
                    runtime.send(answer)
        self.fail('Test-driver step guard exceeded (not a compiler policy)')

    def check(self,id,pointer,values):
        schema=self.selected(id,pointer)
        for candidate,expected in values:
            with self.subTest(id=id,pointer=pointer,candidate=candidate):
                self.assertEqual(validator_for(schema).is_valid(candidate),expected,'Fixture disagrees with independent oracle')
                accepted,result,trace=self.reachable(schema,candidate)
                self.assertEqual(accepted,expected,dict(result=result,trace=trace))

    def test_asymmetric_open_branches(self):
        mysql=dict(host='',port=1,sslMode=False,username='x',password='',database='x')
        self.check('Snowplow/sp_353_Normalized','/properties/parameters/properties/database',[
            ({'mysql':mysql,'postgresql':0},True),({'mysql':mysql},True),
            ({'postgresql':mysql},True),({'postgresql':mysql,'unknown':0},False)])
        self.check('274','/$defs/source/properties/overlays/items',[
            ({'location':'x'},True),({'fallbackCodeSamplesLanguage':'python','location':0},True),
            ({'fallbackCodeSamplesLanguage':'python','extra':{'x':[1]}},True),({},False)])

    def test_optional_empty_alternatives(self):
        self.check('Github_hard/o76582','/definitions/sslProfileType',[
            ({},True),({'f5ProfileName':'x'},True),({'f5ProfileNames':['x'],'extra':0},True),
            ({'extra':0},False)])
        ptr='/patternProperties/^iglu:/items/properties/conditions/items/properties/value'
        self.check('Snowplow/sp_310_Normalized',ptr,[({},True),({'size':{'eq':1}},True),
            ({'size':{'eq':1,'lt':2}},False),({'value':1,'regex':'x'},False),('x',True)])

    def test_closed_record_signatures(self):
        for id in ['Github_medium/o39137','Github_hard/o29813']:
            self.check(id,'/definitions/fileReplacement',[
                ({'src':'x','replaceWith':'y'},True),({'replace':'x','with':'y'},True),
                ({'src':'x','replaceWith':'y','replace':'x','with':'y'},False)])
        self.check('ge-semtk_semtk_manifest_config_schema.json','/properties/steps/items',[
            ({'data':'x'},True),({'model':'x'},True),({'nodegroups':'x'},True),
            ({'manifest':'x'},True),({'copygraph':{'from-graph':'x','to-graph':'y'}},True),
            ({'data':'x','model':'y'},False)])
        self.check('Github_medium/o71820','/definitions/healthMonitorType',[
            ({'name':'x'},True),({'name':'x','type':'tcp'},True),({'name':'x','interval':1},False)])

    def test_frontend_and_column_partitions(self):
        for id in ['Github_medium/o76576','Github_hard/o76577','Github_hard/o76582']:
            first=self.schemas[id]['definitions']['frontendIAppType']
            iapp={k:({'name':'x','columns':[]} if k=='iappPoolMemberTable' else {} if k in ('iappOptions','iappVariables') else 'x') for k in first['required']}
            vs={'partition':'x','virtualAddress':{'bindAddr':'x','port':1}}
            self.check(id,'/properties/virtualServer/properties/frontend',[(iapp,True),(vs,True),(dict(iapp,virtualAddress=vs['virtualAddress']),False)])
        for id in ['Github_hard/o76577','Github_hard/o76582']:
            self.check(id,'/definitions/frontendIAppType/properties/iappPoolMemberTable/properties/columns/items',[
                ({'name':'x','kind':'IPAddress'},True),({'name':'x','kind':'Port'},True),
                ({'name':'x','value':'x'},True),({'name':'x','value':'x','kind':'Port'},False)])

    def test_static_closure_and_presence_xor(self):
        self.check('cgi-italy_insula_vector-collection-render-config.schema.json','',[
            ({'mode':'raster','extra':1},True),({'mode':'vector','extra':1},False),
            ({'mode':'vector','options':{'optimizeSpeed':True}},True),
            ({'mode':'vector','options':{'extra':1}},False)])
        self.check('domstolene_esas-kontrakt_domsavgjoerelse.schema.json','/definitions/varighet',[
            ({'ubestemtTid':False},True),({'ubestemtTid':True},True),({},False)])
        self.check('xwingtmg_xwing-data2_ship.schema.json','/properties/stats/items',[
            ({'type':'agility','value':0},True),({'type':'agility','value':0,'recovers':0},True),
            ({'type':'attack','value':1,'arc':'Front Arc'},True),({'type':'attack','value':1},False)])

    def test_optional_controller_and_contains_absence(self):
        base=dict(station_id='AQ-0000',turbidity_ntu=0,salinity_psu=0,dissolved_oxygen_mg_per_l=0,samples=[{'timestamp':'','pH':7}])
        self.check('eval-301','',[(dict(base,bloom_severity='low'),True),
            (dict(base,microalgae_bloom=False),True),(base,False),
            (dict(base,microalgae_bloom=False,bloom_severity='low'),False),
            (dict(base,microalgae_bloom=True,bloom_severity='low',samples=[{'timestamp':'','pH':7,'chlorophyll_ug_per_l':0}]),False),
            (dict(base,microalgae_bloom=True,bloom_severity='low',samples=[{'timestamp':'','pH':7,'chlorophyll_ug_per_l':10}]),True)])

    def test_finite_conditional_consequences(self):
        s=self.selected('eval-247');base={k:[] for k in ['lineage','training_sessions','feather_molt_records']}
        base.update(callsign_prefix='FAL-AA00',banded_id='BID-000000',species_code='Falco_subbuteo',breeding_status='dormant',nest_box_id=None,
                    training_sessions=[{'session_id':'TS-000000','date':'0000-00-00','sorties':[]}])
        self.check('eval-247','',[(base,True),(dict(base,breeding_status='active'),False),
             (dict(base,breeding_status='active',nest_box_id='NBX-AAA'),True)])
        base=dict(callsign_prefix='AA-A',race_category='night',release_coordinates={'grid_ref':'AA000000','elevation_m':0},homing_coefficient=None)
        light={'lux_at_release':0,'moon_phase_code':'new'};wind={'mean_speed_ms':0,'gust_factor':0}
        self.check('eval-314','',[(dict(base,luminosity_trace=light),True),(base,False),
            (dict(base,luminosity_trace=light,wind_profile=wind),False),
            (dict(base,race_category='sprint',wind_profile=wind),True)])
        self.check('eval-309','/properties/specimens/items',[
            ({'specimen_id':'MSM-00000','species_guess':'x','cap_diameter_mm':0,'edibility_class':'poisonous','toxin_tests':[{}]},True),
            ({'specimen_id':'MSM-00000','species_guess':'x','cap_diameter_mm':0,'edibility_class':'poisonous'},False)])

    def test_same_controller_dispatches(self):
        self.check('271','/properties/nodes/items',[
            ({'id':'x','label':'x','kind':'function','function':'x','args':[],'kwargs':{}},True),
            ({'id':'x','label':'x','kind':'data','type':'x'},True),
            ({'id':'x','label':'x','kind':'data'},False)])
        self.check('527','/properties/rows/items/items',[
            ({'name':'x','header':'x','type':'direct-complex','text':[{'type':'exists','text':'x','value':'x'}]},True),
            ({'name':'x','header':'x','type':'direct-complex','text':[{'type':'match','text':'x','ifdata':'x','matches':True}]},True),
            ({'name':'x','header':'x','type':'direct-complex','text':[{'type':'exists','text':'x'}]},False)])
        self.check('664','/properties/clock',[
            ({'type':'digital','position':'top-left','dateFormat':'x','timeFormat':'x'},True),
            ({'type':'analog','position':'top-left','style':'light'},True),
                        ({'type':'digital','position':'top-left'},False)])

    def test_binary_clock_branch_is_reachable_by_explicit_index(self):
        schema=self.selected('664','/properties/clock')
        candidate={'type':'binary','position':'top-left','dateFormat':'x','style':'dark'}
        self.assertTrue(validator_for(schema).is_valid(candidate))
        # Establish actual language reachability independently of misleading menu
        # schema metadata. The label test below separately detects that defect.
        artifact=self.artifact(schema)
        index=next(i for i,b in enumerate(artifact['plan']['branches'])
                   if any(s['name']=='type' and s['plan'].get('values')==['binary']
                          for s in b['plan']['slots']))
        accepted,result,trace=self.reachable(schema,candidate,first_choice=index)
        self.assertTrue(accepted,dict(result=result,trace=trace))

    def test_clock_menu_metadata_matches_forced_controller(self):
        schema=self.selected('664','/properties/clock')
        artifact=self.artifact(schema)
        self.assertEqual(artifact['plan']['op'],'union')
        witness={'type':'binary','position':'top-left','dateFormat':'x','style':'dark'}
        matching=[i for i,b in enumerate(artifact['plan']['branches'])
                  if validator_for(json.loads(b['option']['schema_json'])).is_valid(witness)]
        expected=[i for i,b in enumerate(artifact['plan']['branches'])
                  if any(s['name']=='type' and s['plan'].get('values')==['binary']
                         for s in b['plan']['slots'])]
        self.assertEqual(matching,expected,
            'Clock menu metadata must bind the controller value enforced by its branch')

    def test_shopware_only_inner_multi_is_impossible(self):
        id='JsonSchemaStore/shopware-project-schema'
        self.check(id,'/definitions/EntitySyncFilter',[
            ({'type':'multi','field':'x','queries':[]},True),({'type':'multi','field':'x'},False)])
        self.check(id,'/definitions/EntitySyncFilterInner',[
            ({'type':'equals','field':'x'},True),({'type':'multi','field':'x','queries':[]},False),({'type':'multi','field':'x'},False)])
