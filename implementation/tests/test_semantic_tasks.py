import json
from pathlib import Path
import unittest
from implementation.run_semantic_tasks import run, parse_final

class SemanticTasks(unittest.TestCase):
    def test_response_frames(self):
        self.assertEqual(parse_final('"a\\n!FAIL EVIDENCE_MISSING"'), 'a\n!FAIL EVIDENCE_MISSING')
        self.assertEqual(parse_final('"unfinished\n!FAIL EVIDENCE_MISSING'), {'failure':'EVIDENCE_MISSING'})
        for text in ['NaN', '```json\n0\n```', '{"a":1,"a":2}', '\n!FAIL unknown']:
            with self.assertRaises(ValueError): parse_final(text)

    def test_all_scripted_tasks(self):
        tasks=json.loads((Path(__file__).resolve().parents[1]/'tasks/semantic_tasks.json').read_text())
        for case in tasks['cases']:
            with self.subTest(case=case['id']):
                result=run(case)
                self.assertTrue(result['checks_passed'])
                for step in result['trace']:
                    self.assertNotIn('script',step['packet'])
                    self.assertNotIn('expected',step['packet'])

if __name__=='__main__':
    unittest.main()
