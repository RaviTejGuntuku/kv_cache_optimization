import json
from pathlib import Path
import tempfile
import unittest
from implementation.prepared_schema import PreparedSchema
from implementation.tests.test_semantic_question_generation import ScriptedAnswers
from implementation.tests.test_sequential_holes import Tokenizer


class ContextDiagnosticsTests(unittest.TestCase):
    def test_large_hole_allowance_is_reported_not_silently_shrunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'vocab.json'
            path.write_text(json.dumps({'vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256}))
            tokenizer=Tokenizer()
            with PreparedSchema.prepare({'type':'string'},path,tokenizer,257,
                    completion_policy={'max_value_bytes':64},measure_mass=False) as handle:
                first=handle.generate_semantic(ScriptedAnswers(tokenizer,['"A"']),'Source value A')
                input_tokens=first['trace'][0]['input_tokens']
                tight=ScriptedAnswers(tokenizer,['"A"']);tight.context=input_tokens+4
                result=handle.generate_semantic(tight,'Source value A')
                budget=result['trace'][0]['context_budget']
                self.assertEqual(budget['remaining_answer_tokens'],4)
                self.assertGreater(budget['certified_hole_allowance'],4)
                self.assertTrue(budget['maximum_allowance_exceeds_remaining_context'])
                self.assertFalse(budget['full_hole_reservation'])
                self.assertFalse(budget['source_truncated'])
                self.assertTrue(result['schema_valid'])
                self.assertEqual(result['trace'][0]['hole_token_allowance'],first['trace'][0]['hole_token_allowance'])
                self.assertEqual(tight.calls[0]['context_budget'],budget)
                full=ScriptedAnswers(tokenizer,[]);full.context=1
                failure=handle.generate_semantic(full,'Source value A')
                self.assertEqual(failure['result']['code'],'CONTEXT_LIMIT_EXCEEDED')
                self.assertEqual(failure['trace'][0]['context_budget']['remaining_answer_tokens'],0)
                self.assertFalse(failure['trace'][0]['model_call_started'])
                self.assertEqual(full.calls,[])


if __name__=='__main__':unittest.main()
