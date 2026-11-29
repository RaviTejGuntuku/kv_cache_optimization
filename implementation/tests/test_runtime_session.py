"""Interactive execution must expose the same decisions as diagnostic replay."""
import unittest
from implementation.tests import test_finite as finite
from implementation.runtime_session import RuntimeSession
from implementation.probe_generation import steer
from implementation.run_semantic_tasks import exact_json


class RuntimeSessions(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def artifact_file(self, artifact):
        path = self.path / 'session-artifact.json'
        path.write_text(exact_json(artifact))
        return path

    def compare_execution(self, schema, candidate, budget=200):
        artifact = self.compile(schema, budget)['artifact']
        answers = []
        with RuntimeSession(self.artifact_file(artifact)) as session:
            while True:
                actual = session.receive()
                replay = self.call(finite.RUNTIME, artifact, answers)
                self.assertEqual(actual, replay)
                if actual['status'] != 'need_input':
                    break
                answer = steer(candidate, actual)
                if actual.get('response_codec') in ('json_number_text','json_object_text','json_value_text'):
                    answer = exact_json(answer)
                answers.append(answer)
                session.send(answer)
            self.assertEqual(actual['status'], 'success')
            self.assertEqual(actual['value'], candidate)
        self.assertIsNotNone(session.process.poll())

    def test_state_and_decisions_match_replay(self):
        cases = [
            ({'type':'array','items':{'enum':['a','b','c']},'uniqueItems':True,
              'contains':{'const':'b'},'minItems':2,'maxItems':3}, ['c','b','a']),
            ({'type':'object','properties':{'mode':{'enum':['air','ground']},'wrap':{'type':'boolean'}},
              'required':['mode'],'additionalProperties':False,
              'if':{'properties':{'mode':{'const':'air'}}},'then':{'required':['wrap']}},
             {'mode':'air','wrap':True}),
            ({'type':'object','additionalProperties':{'type':'string'}}, {'a':'one','b':'two'}),
            ({'type':'array','prefixItems':[{'enum':['a','long']}],'items':{'const':'tail'},
              'minItems':2,'maxItems':2}, ['long','tail']),
            ({'enum':[{'large':9007199254740993},None]}, {'large':9007199254740993}),
        ]
        for schema,candidate in cases:
            with self.subTest(schema=schema):
                self.compare_execution(schema,candidate)

    def test_terminal_errors_and_cancel_cleanup(self):
        artifact = self.compile({'enum':['a','b']})['artifact']
        path = self.artifact_file(artifact)
        for answer in [2, {'failure':'EVIDENCE_MISSING'}]:
            with RuntimeSession(path) as session:
                self.assertEqual(session.receive()['status'],'need_input')
                session.send(answer)
                self.assertEqual(session.receive(), self.call(finite.RUNTIME,artifact,[answer]))
        with RuntimeSession(path) as session:
            self.assertEqual(session.receive()['status'],'need_input')
        self.assertIsNotNone(session.process.poll())
        with RuntimeSession(path) as session:
            session.receive()
            session.process.stdin.write('not-json\n')
            session.process.stdin.flush()
            self.assertEqual(session.receive()['code'],'MODEL_OUTPUT_INVALID')

    def test_deterministic_success_and_invalid_artifact(self):
        self.compare_execution({'const':{'x':[True,None]}},{'x':[True,None]})
        artifact = self.compile({'const':'ok'})['artifact']
        artifact['plan']['min_bytes'] += 1
        with RuntimeSession(self.artifact_file(artifact)) as session:
            self.assertEqual(session.receive()['code'],'INVALID_ARTIFACT')

    def test_ready_handshake_precedes_deterministic_execution(self):
        events = []
        artifact = self.compile({'const':{'x':[True,None]}})['artifact']
        with RuntimeSession(self.artifact_file(artifact), on_ready=lambda:events.append('ready')) as session:
            self.assertEqual(events, ['ready'])
            self.assertEqual(session.receive()['value'], {'x':[True,None]})
        artifact['plan']['min_bytes'] += 1
        events.clear()
        with self.assertRaisesRegex(RuntimeError, 'initialization failed'):
            RuntimeSession(self.artifact_file(artifact), on_ready=lambda:events.append('ready'))
        self.assertEqual(events, [])

    def test_live_driver_matches_replay_and_closes_on_failure(self):
        from implementation.live_pilot import execute, pilot_case
        from implementation.run_benchmark_tasks import scores_case
        case,_ = pilot_case()
        script = scores_case()['script']
        reports = []
        for mode in ['replay','interactive']:
            answers = iter(script)
            reports.append(execute(case,lambda packet,decision:
                                   dict(wire=exact_json(next(answers)['response'])),runtime_mode=mode))
        for report in reports:
            self.assertGreaterEqual(report.pop('compile_seconds'),0)
        self.assertEqual(reports[0],reports[1])
        self.assertTrue(reports[1]['schema_valid'])

    def test_closed_answer_stream_is_terminal(self):
        artifact = self.compile({'type':'string'})['artifact']
        with RuntimeSession(self.artifact_file(artifact)) as session:
            self.assertEqual(session.receive()['status'],'need_input')
            session.process.stdin.close()
            self.assertEqual(session.receive()['code'],'INPUT_ERROR')
