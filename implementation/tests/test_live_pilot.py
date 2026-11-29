from decimal import Decimal
import unittest
from unittest.mock import patch
from implementation.live_pilot import execute,pilot_case,profile_for,SGLangAnswers
from implementation.run_benchmark_tasks import scores_case
from implementation.run_semantic_tasks import exact_json


class LivePilotTests(unittest.TestCase):
    def test_provider_receives_original_context_without_reference(self):
        case,task=pilot_case(); script=scores_case()['script']; calls=[]
        def provider(packet,decision):
            self.assertEqual(packet['task'],task['input']['prompt_or_description'])
            self.assertNotIn('reference',packet); self.assertNotIn('script',packet)
            current=script[len(calls)]
            self.assertEqual(decision['path'],current['path'])
            calls.append(profile_for(decision))
            return dict(wire=exact_json(current['response']))
        report=execute(case,provider)
        self.assertTrue(report['schema_valid']); self.assertEqual(len(calls),12)
        self.assertEqual(report['result']['value'][0]['score'],Decimal('92.5'))

    def test_wrong_but_valid_and_backend_failure(self):
        case,_=pilot_case()
        report=execute(case,lambda packet,decision:dict(wire='0'))
        self.assertEqual(report['result']['value'],[]) # Valid schema, wrong task answer; no gold leaked to generation.
        report=execute(case,lambda packet,decision:dict(wire='not JSON'))
        self.assertEqual(report['result']['code'],'MODEL_OUTPUT_INVALID')
        self.assertNotIn('value',report['result'])
        report=execute(case,lambda packet,decision:dict(wire='3'),max_holes=1)
        self.assertEqual(report['result']['code'],'HOLE_LIMIT_EXCEEDED')

    def test_http_contract_and_incomplete_generation(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                assert kwargs['enable_thinking'] is False
                assert kwargs['tokenize'] is False
                return 'CHAT:'+messages[0]['content']
        case,_=pilot_case()
        from implementation.run_semantic_tasks import prompt_packet
        decision=dict(path='',kind='COUNT',min_count=0,max_count=30,committed={})
        packet=prompt_packet(case,decision,0)
        client=SGLangAnswers('http://localhost:30000',Tokenizer(),'serialized-processor')
        with patch('requests.post') as post:
            post.return_value.json.return_value=dict(text='3',meta_info={'finish_reason':{'type':'stop'}})
            self.assertEqual(client(packet,decision)['wire'],'3')
            body=post.call_args.kwargs['json']
            self.assertEqual(body['sampling_params']['max_new_tokens'],64)
            self.assertEqual(body['sampling_params']['custom_params']['mask_profile'],'count')
            self.assertEqual(body['custom_logit_processor'],'serialized-processor')
            self.assertNotIn('reference',body)
            post.return_value.json.return_value=dict(text='3',meta_info={'finish_reason':{'type':'length'}})
            with self.assertRaisesRegex(RuntimeError,'MODEL_DID_NOT_STOP'): client(packet,decision)
