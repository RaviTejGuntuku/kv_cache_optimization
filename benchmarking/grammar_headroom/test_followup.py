import unittest
from benchmarking.grammar_headroom.bfcl_adapter import parse_calls
from benchmarking.grammar_headroom.freeze_followup import convert_bfcl
from benchmarking.grammar_headroom.constraints import support_issues
from benchmarking.grammar_headroom.stream_analyze import score


class FollowupTests(unittest.TestCase):
    def test_no_semantic_repair(self):
        self.assertEqual(parse_calls('[{"name":"f","arguments":{"x":2}}]'),[{'f':{'x':2}}])
        self.assertEqual(parse_calls('f(x=2)',True),[{'f':{'x':2}}])
        with self.assertRaises(SyntaxError):parse_calls('The answer is f(x=2)',True)
        with self.assertRaises(ValueError):parse_calls('[{"name":"f","arguments":{},"extra":1}]')

    def test_preserve_schema_constraints_in_type_conversion(self):
        source={'type':'dict','required':['a'],'properties':{'a':{'type':'float','minimum':3}}}
        result=convert_bfcl(source)
        self.assertEqual(result['properties']['a'],{'type':'number','minimum':3})
        self.assertEqual(source['type'],'dict')
        self.assertTrue(support_issues(result))

    def test_interruptions_are_not_syntax_failures(self):
        task={'schema':{'type':'object'},'benchmark':'SchemaBench'}
        record={'completion':'time_limit','condition':{},'output':'{'}
        outcome=score(record,task,None,None)
        self.assertIsNone(outcome['json_syntax_ok']);self.assertIsNone(outcome['schema_ok'])
        self.assertFalse(outcome['success'])
        record['completion']='complete'
        self.assertFalse(score(record,task,None,None)['json_syntax_ok'])
        record['output']='[]'
        outcome=score(record,task,None,None)
        self.assertTrue(outcome['json_syntax_ok']);self.assertFalse(outcome['schema_ok'])


if __name__=='__main__':unittest.main()
