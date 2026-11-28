import unittest
from benchmarking.grammar_headroom.api_followup import consume,request


class ApiTests(unittest.TestCase):
    def test_raw_requests(self):
        for provider in ['openai','anthropic']:
            body=request(provider,'exact inline schema')
            self.assertNotIn('tools',body);self.assertNotIn('response_format',body)
            self.assertNotIn('format',body.get('text',{}))
            self.assertEqual(body.get('input',body.get('messages'))[0]['content'],'exact inline schema')

    def test_openai_output_limit_is_not_grammar_failure(self):
        state=dict(output='')
        consume(state,dict(type='response.output_text.delta',delta='{'),'openai')
        consume(state,dict(type='response.incomplete',response=dict(status='incomplete',incomplete_details={'reason':'max_output_tokens'})),'openai')
        self.assertEqual(state['output'],'{');self.assertEqual(state['completion'],'output_limit')

    def test_anthropic_thinking_not_scored_as_output(self):
        state=dict(output='')
        consume(state,dict(type='content_block_delta',delta=dict(type='thinking_delta',thinking='private')),'anthropic')
        consume(state,dict(type='content_block_delta',delta=dict(type='text_delta',text='{}')),'anthropic')
        consume(state,dict(type='message_delta',delta=dict(stop_reason='end_turn'),usage={'output_tokens':10}),'anthropic')
        consume(state,dict(type='message_stop'),'anthropic')
        self.assertEqual(state['output'],'{}');self.assertEqual(state['completion'],'complete')


if __name__=='__main__':unittest.main()
