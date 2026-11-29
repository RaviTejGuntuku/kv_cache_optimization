import unittest
from unittest.mock import patch
from .headroom44_pipeline import batch_plan


class BatchPlanTests(unittest.TestCase):
    def test_more_shards_are_chosen_when_two_batches_exceed_dev_limit(self):
        with patch('benchmarking.grammar_headroom.headroom44_pipeline.projection',
                   side_effect=lambda root,workers:[38000/workers+300]*workers) as forecast:
            batches,seconds=batch_plan('pilot')
        self.assertEqual(batches,4)
        self.assertTrue(all(t<=6300 for t in seconds))
        self.assertEqual([c.kwargs['workers'] for c in forecast.call_args_list],[2,4,6,8])

    def test_no_full_batch_is_planned_if_even_eight_shards_exceed_limit(self):
        with patch('benchmarking.grammar_headroom.headroom44_pipeline.projection',return_value=[7000]):
            with self.assertRaisesRegex(RuntimeError,'exceeds'):
                batch_plan('pilot')


if __name__=='__main__':unittest.main()
