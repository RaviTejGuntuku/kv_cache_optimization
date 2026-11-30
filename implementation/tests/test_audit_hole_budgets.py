import unittest
from implementation.audit_hole_budgets import audit_task, summarize_certificate, reference_reachability
from unittest.mock import patch
from implementation.context_admission import ContextAdmissionError


class AuditHoleBudgetsTests(unittest.TestCase):
    def certificate(self):
        return dict(status='admitted', required_context_tokens=100, context_limit=101,
            initial_prefix_tokens=1, maximum_holes=3, maximum_path_tokens=200,
            maximum_independent_hole_tokens=99, per_hole_bounds=[
                dict(path='/a', question_tokens=5, answer_tokens=10),
                dict(path='/b', question_tokens=4, answer_tokens=80)])

    def test_summary_keeps_largest_hole_without_full_inventory(self):
        result = summarize_certificate(self.certificate())
        self.assertEqual(result['largest_hole']['path'], '/b')
        self.assertNotIn('per_hole_bounds', result)

    def test_reference_replay_distinguishes_value_outside_policy(self):
        task = dict(id='reference', schema={'type':'array','items':{'type':'string'}}, reference=['ok'])
        self.assertEqual(reference_reachability(task,8)['status'], 'reference_reachable')
        task['reference'] = ['a'*20]
        self.assertEqual(reference_reachability(task,8)['status'], 'reference_not_reached')

    def test_refusal_is_not_a_preparation_failure(self):
        with patch('implementation.audit_hole_budgets.PreparedSchema.prepare') as prepare:
            handle = prepare.return_value
            handle.preflight_context.side_effect = ContextAdmissionError(self.certificate())
            row = audit_task(dict(id='example',schema={'type':'string'},
                input={'prompt_or_description':'Extract.'}),None,'test',100,'unused',257,256)
            self.assertEqual(row['status'], 'execution_configuration_rejected')
            self.assertEqual(row['policy']['max_items'],16)
            handle.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
