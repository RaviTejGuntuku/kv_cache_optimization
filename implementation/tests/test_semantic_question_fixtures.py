"""Real-schema fixture reachability and atomic optional dependency bookkeeping."""
import json
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest
from experiments.analysis.semantic_question_fixture_audit import fixture,TASKS,IDENTITIES
from implementation.sequential_run import prepare_strict_source
from implementation.completion_certificate import certify_artifact
from implementation.runtime_session import RuntimeSession
from implementation.run_semantic_tasks import exact_json
from implementation.schema_validation import validator_for

class SemanticQuestionFixtures(unittest.TestCase):
    def test_real_task_questions_are_atomic_at_targeted_paths(self):
        tasks={t['id']:t for t in json.loads(TASKS.read_text(),parse_float=Decimal)['tasks']}
        for identity in IDENTITIES:
            with self.subTest(identity=identity):
                result=fixture(tasks[identity])
                self.assertTrue(result['schema_valid'])
                self.assertTrue(result['reference_reachable'])

    def test_optional_atomic_value_propagates_presence_dependency(self):
        schema={'type':'object','properties':{'trigger':{'type':'string'},'evidence':{'type':'boolean'}},
                'additionalProperties':False,'dependentRequired':{'trigger':['evidence']}}
        prepared=prepare_strict_source(schema,'',completion_policy={'max_value_bytes':32})
        self.assertEqual(prepared['compiled']['status'],'compiled',prepared)
        artifact=certify_artifact(prepared['compiled']['artifact'],{'max_value_bytes':32})['artifact']
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'plan.json';path.write_text(exact_json(artifact))
            for present in (True,False):
                with self.subTest(present=present),RuntimeSession(path,semantic=True) as runtime:
                    request=runtime.receive();self.assertEqual((request['kind'],request['path']),('OPTIONAL_VALUE','/trigger'))
                    runtime.send('"yes"' if present else '{"missing":true}')
                    request=runtime.receive()
                    if present:
                        self.assertEqual(request['kind'],'CHOICE')
                        runtime.send(request['options'].index(True))
                    else:
                        self.assertEqual(request['kind'],'OPTIONAL_VALUE');runtime.send('{"missing":true}')
                    result=runtime.receive();self.assertEqual(result['status'],'success',result)
                    self.assertEqual(result['value'],{'trigger':'yes','evidence':True} if present else {})
                    self.assertTrue(validator_for(schema).is_valid(result['value']))

if __name__=='__main__':unittest.main()
