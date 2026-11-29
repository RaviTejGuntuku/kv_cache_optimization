import unittest
from experiments.analysis.warm_comparison_report import summarize

class WarmReport(unittest.TestCase):
    def test_independent_validation_and_repetition_identity(self):
        manifest={'tasks':[{'id':'a','schema':{'const':1}}]}
        rows=[dict(id='a',system='plain',repetition=i,total_seconds=t,result={'status':'success','value':v},schema_valid=True)
              for i,t,v in [(0,9,1),(1,1,2),(2,3,1)]]
        result=summarize(dict(results=rows,repetitions=3),manifest)[0]
        self.assertEqual(result['valid'],2)
        self.assertEqual(result['repeat_median_seconds'],2)
        self.assertEqual(result['repeat_valid'],1)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            summarize(dict(results=rows+[rows[0]]),manifest)

    def test_incomplete_run_does_not_invent_repetitions(self):
        result=summarize(dict(repetitions=3,results=[dict(id='a',system='plain',repetition=0,total_seconds=2,result={'status':'error'})]),
                         {'tasks':[{'id':'a','schema':True}]})[0]
        self.assertEqual(result['valid'],0)
        self.assertEqual(result['expected_repetitions'],3)
        self.assertEqual(result['attempts'],1)
        self.assertIsNone(result['repeat_median_seconds'])
