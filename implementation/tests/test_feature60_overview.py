import unittest
from experiments.analysis.feature60_overview import metric,paired_rows,memory_delta,gpu_delta,main_reports

class OverviewTests(unittest.TestCase):
    def test_only_paired_valid_same_condition(self):
        rows=[dict(id='a',repetition=0,system=s,condition='resident',status=t) for s,t in [('ours','valid_completion'),('xgrammar_ordered','schema_invalid')]]
        self.assertEqual(paired_rows({'rows':rows},'resident'),[])
        rows[1]['status']='valid_completion'
        self.assertEqual(len(paired_rows({'rows':rows},'resident')),1)
        self.assertEqual(paired_rows({'rows':rows},'cold'),[])

    def test_missing_is_not_zero_and_mass_is_step_weighted(self):
        pairs=[({'v':2},{'v':4}),({'v':9},{})]
        self.assertEqual(metric(pairs,lambda r:r.get('v')),([2,4],1))
        self.assertEqual(metric([({'v':(1,10)},{'v':(2,10)}),({'v':(1,90)},{'v':(3,90)})],lambda r:r['v'],True),([2,5],2))
        self.assertEqual(metric([],lambda r:r),([None,None],0))

    def test_memory_requires_baseline_and_all_models_required(self):
        self.assertIsNone(memory_delta({}));self.assertIsNone(gpu_delta({}))
        self.assertEqual(main_reports([]),[])
        self.assertEqual(gpu_delta({'gpu_memory':{'baseline_allocated_bytes':1024,'peak_allocated_bytes':1024+2**20}}),1)

if __name__=='__main__':unittest.main()
