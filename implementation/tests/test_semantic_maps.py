"""Atomic scalar maps retain the same native constructor constraints."""
import json
from decimal import Decimal
from pathlib import Path
import tempfile
import subprocess
import unittest
from implementation.tests.test_semantic_local_answers import SemanticLocalAnswers
from implementation.sequential_run import prepare_strict_source
from implementation.completion_certificate import certify_artifact
from implementation.runtime_session import RuntimeSession
from implementation.run_semantic_tasks import exact_json
from implementation.probe_generation import lookup,MISSING,steer,canonical_wire,numeric_probe_wire,equal
from implementation.schema_validation import validator_for

class SemanticMaps(unittest.TestCase):
    setUp=SemanticLocalAnswers.setUp
    call=SemanticLocalAnswers.call
    compile=SemanticLocalAnswers.compile
    start=SemanticLocalAnswers.start
    send=SemanticLocalAnswers.send
    mask=SemanticLocalAnswers.mask

    def test_cyclic_procedure_artifact_rejected_before_map_preparation(self):
        from implementation.tests.test_finite import RUNTIME
        schema={'type':'object','additionalProperties':{'type':'string'}}
        compiled=self.compile(schema);self.assertEqual(compiled['status'],'compiled',compiled)
        for procedures in ([{'op':'call','procedure':0,'min_bytes':2}],
                           [{'op':'call','procedure':1,'min_bytes':2},
                            {'op':'call','procedure':0,'min_bytes':2}]):
            with self.subTest(procedures=procedures):
                artifact={**compiled['artifact'],'procedures':procedures}
                path=self.path/'cycle.json';path.write_text(exact_json(artifact))
                process=subprocess.run([str(RUNTIME),str(path),'--interactive-semantic-ready'],
                    input='',capture_output=True,text=True,timeout=5)
                response=json.loads(process.stdout)
                self.assertEqual(response['code'],'INVALID_ARTIFACT')
                self.assertIn('earlier verified body',response['message'])
                self.assertNotIn('ready',process.stdout)

    def test_missing_shaped_map_is_data(self):
        schema={'type':'object','additionalProperties':{'type':'boolean'}}
        request=self.start(schema);self.assertEqual(request['kind'],'MAP_VALUE')
        self.assertEqual(request['role'],'scalar_mapping');self.assertFalse(request['allow_missing'])
        self.assertEqual(self.mask('{"missing":true}','{"missing":"true"}','{"a":true,"a":false}'),[True,False,False])
        result=self.send('{"missing":true}');self.assertEqual(result['value'],{'missing':True})

    def test_optional_map_retains_presence_and_null_value(self):
        schema={'type':'object','properties':{'labels':{'type':'object','additionalProperties':{'type':['string','null']}}},'additionalProperties':False}
        request=self.start(schema);self.assertEqual(request['kind'],'PRESENCE')
        request=self.send(1);self.assertEqual(request['kind'],'MAP_VALUE')
        result=self.send('{"env":"prod","empty":null}');self.assertEqual(result['value'],{'labels':{'env':'prod','empty':None}})

    def test_dictionary_key_domains_counts_and_unicode(self):
        schema={'type':'object','patternProperties':{'^a':{'type':'boolean'}},'additionalProperties':False,'minProperties':2,'maxProperties':2}
        request=self.start(schema);self.assertEqual(request['kind'],'MAP_VALUE')
        self.assertEqual(self.mask('{"a1":true,"a2":false}','{"a1":true}','{"a1":true,"b":false}',
                                  '{"a1":true,"a2":false,"a3":true}','{"a1":true,"a1":false}'),
                         [True,False,False,False,False])
        result=self.send('{"aé":true,"a雪":false}');self.assertTrue(validator_for(schema).is_valid(result['value']))

    def test_map_completion_reserves_suffix_under_byte_budget(self):
        schema={'type':'object','additionalProperties':{'type':'boolean'},'minProperties':1,'maxProperties':2}
        request=self.start(schema,budget=24);self.assertEqual(request['kind'],'MAP_VALUE')
        self.send({'op':'register_vocabulary','vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256})
        steps=0
        while True:
            mask=self.send({'op':'mask'});allowed=[i for i,v in enumerate(mask['allowed']) if v]
            if not allowed:
                self.assertTrue(mask['can_finish']);final=self.send({'op':'finish'});break
            token=32 if 32 in allowed else allowed[0]
            self.send({'op':'accept','bytes':[token]});steps+=1
            self.assertLessEqual(steps,request['max_value_bytes'])
        self.assertEqual(final['status'],'success');self.assertTrue(validator_for(schema).is_valid(final['value']))
        self.assertLessEqual(steps+1,request['max_value_bytes']+1)

    def test_fixed_fields_and_nested_maps_remain_decomposed(self):
        request=self.start({'type':'object','properties':{'fixed':{'type':'string'}},'required':['fixed'],'additionalProperties':{'type':'string'}})
        self.assertEqual(request['kind'],'VALUE')

    def test_real_benchson_maps_are_atomic_and_reference_reachable(self):
        tasks={t['id']:t for t in json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text(),parse_float=Decimal)['tasks']}
        for identity in ('B-kb_899_Normalized','B-kb_97_Normalized','B-kb_95_Normalized',
                         'B-kb_159_Normalized','B-kb_859_Normalized','B-kb_1028_Normalized'):
            with self.subTest(identity=identity):
                task=tasks[identity];policy={'max_value_bytes':4096}
                prepared=prepare_strict_source(task['schema'],'',identity,completion_policy=policy)
                self.assertEqual(prepared['compiled']['status'],'compiled',prepared)
                artifact=certify_artifact(prepared['compiled']['artifact'],policy)['artifact'];maps=[]
                with tempfile.TemporaryDirectory() as directory:
                    path=Path(directory)/'a.json';path.write_text(exact_json(artifact))
                    with RuntimeSession(path,semantic=True) as runtime:
                        while True:
                            request=runtime.receive()
                            if request['status']!='need_input':break
                            if request.get('local_frontier'):
                                value=lookup(task['reference'],request['path'])
                                answer=exact_json({'missing':True}) if value is MISSING else exact_json(value)
                                if request['kind']=='MAP_VALUE':maps.append(request['path'])
                            else:
                                value=steer(task['reference'],request)
                                wire=numeric_probe_wire(value,request) if request.get('response_codec')=='json_number_text' else canonical_wire(value) if 'excluded_wires' in request else exact_json(value)
                                answer=wire if request.get('response_codec') in ('json_number_text','json_value_text','json_object_text') else value
                            runtime.send(answer)
                self.assertEqual(request['status'],'success',request)
                self.assertTrue(equal(request['value'],task['reference']))
                self.assertTrue(validator_for(task['schema']).is_valid(request['value']))
                if identity!='B-kb_95_Normalized':self.assertTrue(any(path.endswith('/labels') for path in maps),maps)
                self.assertTrue(any(path.endswith('/annotations') for path in maps),maps)
                if identity=='B-kb_1028_Normalized':self.assertIn('/parameters',maps)

if __name__=='__main__':unittest.main()
