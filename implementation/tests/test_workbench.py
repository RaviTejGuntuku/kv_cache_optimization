import unittest
from implementation.workbench import Workbench

class WorkbenchTests(unittest.TestCase):
    def test_native_process_survives_handoffs_and_exits_on_completion(self):
        w=Workbench();self.addCleanup(w.close)
        r=w.compile(dict(schema={'type':'array','items':{'enum':['a','b']},'minItems':2,'maxItems':2}))
        native=w.sessions[r['session_id']]['native']
        r=w.answer(dict(session_id=r['session_id'],revision=r['revision'],wire='0'))
        self.assertIs(w.sessions[r['session_id']]['native'],native)
        self.assertIsNone(native.process.poll())
        r=w.answer(dict(session_id=r['session_id'],revision=r['revision'],wire='1'))
        self.assertEqual(r['result']['value'],['a','b'])
        self.assertEqual(native.process.returncode,0)
        self.assertNotIn('native',w.sessions[r['session_id']])

    def test_eviction_and_malformed_answer_close_native_processes(self):
        w=Workbench();self.addCleanup(w.close)
        first=w.compile(dict(schema={'enum':['a','b']}))
        evicted=w.sessions[first['session_id']]['native']
        for _ in range(128):latest=w.compile(dict(schema={'enum':['a','b']}))
        self.assertNotIn(first['session_id'],w.sessions)
        self.assertIsNotNone(evicted.process.poll())
        native=w.sessions[latest['session_id']]['native']
        w.answer(dict(session_id=latest['session_id'],revision=0,wire='bad-json'))
        self.assertIsNotNone(native.process.poll())
        remaining=[s['native'] for s in w.sessions.values() if 'native' in s]
        w.close()
        self.assertTrue(all(n.process.poll() is not None for n in remaining))

    def test_literal_choice_preserves_exact_value_and_prompt(self):
        w=Workbench();self.addCleanup(w.close)
        r=w.compile(dict(schema_text='{"enum":[{"id":9007199254740993},[2]]}'))
        self.assertEqual(r['packet']['options'][0]['value'],{'id':9007199254740993})
        result=w.answer(dict(session_id=r['session_id'],revision=0,wire='0'))
        self.assertEqual(result['result']['value'],{'id':9007199254740993})

    def test_choice_session_and_stale_response(self):
        w=Workbench();self.addCleanup(w.close);r=w.compile(dict(schema={'type':'object','properties':{'mode':{'enum':['air','ground']}},'required':['mode'],'additionalProperties':False},task='Ship by air'))
        self.assertIn('Ship by air',r['prompt'])
        self.assertNotIn('reference',r['packet'])
        request=dict(session_id=r['session_id'],revision=0,wire='0')
        result=w.answer(request)
        self.assertEqual(result['result']['value'],{'mode':'air'})
        with self.assertRaisesRegex(ValueError,'STALE_RESPONSE'):w.answer(request)

    def test_invalid_response_is_terminal_and_abstention_is_explicit(self):
        w=Workbench();self.addCleanup(w.close);r=w.compile(dict(schema={'enum':['yes','no']}))
        failure=w.answer(dict(session_id=r['session_id'],revision=0,wire='99'))
        self.assertEqual(failure['result']['code'],'MODEL_OUTPUT_INVALID')
        self.assertNotIn('value',failure['result'])
        with self.assertRaisesRegex(ValueError,'SESSION_FINISHED'):
            w.answer(dict(session_id=r['session_id'],revision=1,wire='0'))
        r=w.compile(dict(schema={'type':'string'}))
        result=w.answer(dict(session_id=r['session_id'],revision=0,wire='\n!FAIL EVIDENCE_MISSING'))
        self.assertEqual(result['result']['code'],'EVIDENCE_MISSING')

    def test_extra_object_transport(self):
        w=Workbench();self.addCleanup(w.close);r=w.compile(dict(schema={'type':'object'}))
        for wire in ['1','"a"','0','3','0']:
            r=w.answer(dict(session_id=r['session_id'],revision=r['revision'],wire=wire))
        self.assertEqual(r['result']['value'],{'a':3})

    def test_malformed_answer_terminates_session(self):
        w=Workbench();self.addCleanup(w.close);r=w.compile(dict(schema={'type':'string'}))
        failure=w.answer(dict(session_id=r['session_id'],revision=0,wire='not JSON'))
        self.assertEqual(failure['result']['code'],'MODEL_OUTPUT_INVALID')
        with self.assertRaisesRegex(ValueError,'SESSION_FINISHED'):
            w.answer(dict(session_id=r['session_id'],revision=1,wire='"retry"'))

    def test_model_handoff_and_terminal_backend_failure(self):
        from unittest.mock import patch,Mock
        w=Workbench('http://127.0.0.1:8780');self.addCleanup(w.close)
        r=w.compile(dict(schema={'enum':['yes','no']},task='Choose yes'))
        answer=Mock();answer.json.return_value={'wire':'0','metadata':{'finish':'eos'}}
        with patch('requests.post',return_value=answer) as post:
            done=w.ask_model(dict(session_id=r['session_id'],revision=0))
            self.assertEqual(done['result']['value'],'yes')
            self.assertIn('Choose yes',post.call_args.kwargs['json']['prompt'])
            self.assertFalse(post.call_args.kwargs['json']['reasoning'])
        r=w.compile(dict(schema={'type':'string'}))
        answer.json.return_value={'error':'TOKEN_LIMIT_EXCEEDED','partial_wire':'"unfinished'}
        with patch('requests.post',return_value=answer):
            done=w.ask_model(dict(session_id=r['session_id'],revision=0))
        self.assertEqual(done['result']['code'],'TOKEN_LIMIT_EXCEEDED')
        with self.assertRaisesRegex(ValueError,'SESSION_FINISHED'):
            w.ask_model(dict(session_id=r['session_id'],revision=1))

    def test_failure_frame_without_leading_newline(self):
        w=Workbench();self.addCleanup(w.close);r=w.compile(dict(schema={'type':'number'}))
        failure=w.answer(dict(session_id=r['session_id'],revision=0,wire='!FAIL EVIDENCE_MISSING'))
        self.assertEqual(failure['result']['code'],'EVIDENCE_MISSING')

    def test_model_budget_is_global_and_inflight_answers_cannot_race(self):
        from unittest.mock import patch,Mock
        w=Workbench('http://127.0.0.1:8780');self.addCleanup(w.close)
        r=w.compile(dict(schema={'type':'array','items':{'enum':['a','b']},'minItems':2,'maxItems':2},max_model_tokens=2))
        request=dict(session_id=r['session_id'],revision=0)
        def backend(*args,**kwargs):
            self.assertEqual(kwargs['json']['max_tokens'],2)
            with self.assertRaisesRegex(ValueError,'MODEL_REQUEST_IN_FLIGHT'):w.ask_model(request)
            with self.assertRaisesRegex(ValueError,'MODEL_REQUEST_IN_FLIGHT'):w.answer(dict(request,wire='1'))
            response=Mock();response.json.return_value={'wire':'0','metadata':{'output_tokens':2}};return response
        with patch('requests.post',side_effect=backend):r=w.ask_model(request)
        self.assertEqual(r['remaining_model_tokens'],0)
        with patch('requests.post') as post:
            stopped=w.ask_model(dict(session_id=r['session_id'],revision=1))
            post.assert_not_called()
        self.assertEqual(stopped['result']['code'],'TOKEN_LIMIT_EXCEEDED')

    def test_backend_health_is_not_inferred_from_configuration(self):
        from unittest.mock import patch,Mock
        import requests
        w=Workbench('http://127.0.0.1:8780');self.addCleanup(w.close)
        with patch('requests.get',side_effect=requests.ConnectionError):self.assertFalse(w.model_info()['model_available'])
        response=Mock();response.json.return_value={'ready':True,'model':'test-model'}
        with patch('requests.get',return_value=response):self.assertEqual(w.model_info(),{'model_available':True,'model':'test-model'})

    def test_schema_text_preserves_decimal_bounds(self):
        from implementation.run_semantic_tasks import parse_json
        from implementation.workbench import pretty_schema
        wire='{"type":"integer","minimum":1.00000000000000000001,"maximum":1}'
        schema=parse_json(wire)
        self.assertEqual(parse_json(pretty_schema(schema)),schema)
        w=Workbench();self.addCleanup(w.close)
        self.assertEqual(w.compile(dict(schema_text=wire))['result']['code'],'UNSATISFIABLE_SCHEMA')
        self.assertEqual(w.compile(dict(schema=schema))['result']['code'],'UNSATISFIABLE_SCHEMA')
        for invalid in ['!FAIL EVIDENCE_MISSING','{"type":"number","minimum":NaN}','{"type":"integer","type":"number"}']:
            with self.assertRaises(ValueError):w.compile(dict(schema_text=invalid))

    def test_http_schema_transport_preserves_decimal_bounds(self):
        from http.server import ThreadingHTTPServer
        import json,threading,urllib.request
        from implementation.workbench import make_handler
        w=Workbench();self.addCleanup(w.close)
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(w))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            body=b'{"schema":{"type":"integer","minimum":1.00000000000000000001,"maximum":1}}'
            request=urllib.request.Request(f'http://127.0.0.1:{server.server_port}/api/compile',data=body,headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request) as response:
                self.assertEqual(json.load(response)['result']['code'],'UNSATISFIABLE_SCHEMA')
        finally:
            server.shutdown();server.server_close();thread.join()

    def test_output_display_does_not_round_large_integers(self):
        w=Workbench();self.addCleanup(w.close);r=w.compile(dict(schema_text='{"type":"integer"}'))
        done=w.answer(dict(session_id=r['session_id'],revision=0,wire='9007199254740993'))
        self.assertEqual(done['result']['value'],9007199254740993)
        self.assertIn('9007199254740993',done['result_text'])

    def test_prompt_style_is_fixed_for_the_session(self):
        from implementation.model_prompt import render_concise
        w=Workbench();self.addCleanup(w.close)
        r=w.compile(dict(schema={'type':'string'},prompt_style='concise'))
        self.assertEqual(r['prompt'],render_concise(r['packet']))
        with self.assertRaisesRegex(ValueError,'INVALID_PROMPT_STYLE'):
            w.compile(dict(schema={'type':'string'},prompt_style='unknown'))

    def test_conformance_policy_reaches_prompt_and_backend(self):
        from unittest.mock import patch,Mock
        w=Workbench('http://127.0.0.1:8780');self.addCleanup(w.close)
        for style,policy in [('conformance','conformance_only'),('prefix','source_grounded')]:
            r=w.compile(dict(schema={'enum':['yes','no']},task='Choose yes',prompt_style=style))
            self.assertEqual(r['completion_policy'],policy)
            response=Mock();response.json.return_value={'wire':'0','metadata':{'output_tokens':2}}
            with patch('requests.post',return_value=response) as post:
                done=w.ask_model(dict(session_id=r['session_id'],revision=0))
                payload=post.call_args.kwargs['json']
                self.assertEqual(payload['conformance_only'],style=='conformance')
                self.assertEqual(payload['prompt'],r['prompt'])
            self.assertEqual(done['result']['value'],'yes')

    def test_recursive_call_limit_is_applied_to_session(self):
        w=Workbench();self.addCleanup(w.close)
        schema={'type':'object','properties':{'next':{'$ref':'#'}},'additionalProperties':False}
        stopped=w.compile(dict(schema=schema,generation_limits={'max_recursive_calls':0}))
        self.assertEqual(stopped['result']['value'],{})
        active=w.compile(dict(schema=schema,generation_limits={'max_recursive_calls':1}))
        self.assertEqual(active['result']['path'],'/next')
        self.assertEqual(w.sessions[active['session_id']]['artifact']['max_recursive_calls'],1)
        choice=active['result']['options'].index('include')
        final=w.answer(dict(session_id=active['session_id'],revision=0,wire=str(choice)))
        self.assertEqual(final['result']['value'],{'next':{}})

    def test_catalog_includes_thirty_tasks_with_explicit_provenance(self):
        from implementation.workbench import task_catalog
        from implementation.run_semantic_tasks import parse_json
        tasks=task_catalog()
        self.assertEqual(len(tasks),30)
        self.assertEqual(len({t['id'] for t in tasks}),30)
        extracted=next(t for t in tasks if t['id']=='D12-core-fields')
        self.assertEqual(extracted['provenance'],'Extracted subschema · authored request')
        self.assertEqual(parse_json(extracted['schema_text']),extracted['schema'])
        self.assertTrue(all('reference' not in task for task in tasks))

    def test_regular_matching_schema_handoff_completes_in_one_session(self):
        w=Workbench();self.addCleanup(w.close)
        schema={'type':'array','items':{'type':'string'},'contains':{'pattern':'^primary_'},
                'minItems':2,'maxItems':2,'minContains':0,'maxContains':2}
        r=w.compile(dict(schema=schema,task='Return primary_a followed by other.'))
        self.assertIn('How many',r['prompt'])
        self.assertEqual(r['packet']['domain_restrictions'][0]['matching_schema'],schema['contains'])
        native=w.sessions[r['session_id']]['native']
        for wire in ['1','1','"primary_a"','"other"']:
            r=w.answer(dict(session_id=r['session_id'],revision=r['revision'],wire=wire))
        self.assertEqual(r['result']['value'],['primary_a','other'])
        self.assertEqual(native.process.returncode,0)
