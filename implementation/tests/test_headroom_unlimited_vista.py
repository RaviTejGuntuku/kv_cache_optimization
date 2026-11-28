import unittest
from implementation.headroom_unlimited_vista import selected_cells, classify
from implementation.headroom_replay import load_inputs

class UnlimitedVistaTests(unittest.TestCase):
    def test_selection_is_separate_and_has_no_artificial_caps(self):
        _,manifest,_,hashes=load_inputs()
        cell=selected_cells(manifest,hashes,'Qwen/Qwen3-14B',['benchmark-stress-41'],1900000000)[0]
        self.assertNotEqual(cell['attempt_id'],cell['primary_attempt_id'])
        self.assertEqual(cell['phase'],'unlimited_diagnostic')
        for key in ['answer_tokens','reasoning_tokens','request_seconds']:
            self.assertIsNone(cell['experiment_config'][key])
        # Walltime allocation does not turn the same experiment into a retry.
        later=selected_cells(manifest,hashes,'Qwen/Qwen3-14B',['benchmark-stress-41'],1900001000)[0]
        self.assertEqual(cell['attempt_id'],later['attempt_id'])
        with self.assertRaises(ValueError):
            selected_cells(manifest,hashes,'Qwen/Qwen3-14B',['benchmark-control-01'],1900000000)

    def test_context_and_scheduler_censoring_are_distinct(self):
        self.assertEqual(classify(dict(status='incomplete',stop_reason='request_deadline'))['status'],'allocation_walltime')
        self.assertEqual(classify(dict(status='incomplete',our_result={'code':'CONTEXT_LIMIT_EXCEEDED'}))['status'],'context_limit')
        self.assertEqual(classify(dict(status='runtime_failure',stop_reason='bad mask'))['status'],'runtime_failure')

if __name__=='__main__':unittest.main()
